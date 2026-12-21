#include "pixal3d.h"
#include "naf.h"
#include "trellis_model.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace trellis {

static constexpr int D_DINO   = 1024;   // DINOv3 ViT-L/16 width
static constexpr int N_GLOBAL = 5;      // cls + 4 register tokens
static constexpr int PATCH    = 16;
static constexpr double PI    = 3.14159265358979323846;

static void mat4_mul(const double A[16], const double B[16], double out[16]) {
    double tmp[16] = {};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += A[r * 4 + k] * B[k * 4 + c];
            tmp[r * 4 + c] = s;
        }
    std::copy(tmp, tmp + 16, out);
}

static void mat4_inv(const double M[16], double out[16]) {
    double a[4][8] = {};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = M[r * 4 + c];
        a[r][4 + r] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::fabs(a[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::fabs(a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12 || !std::isfinite(best))
            throw std::invalid_argument("pixal3d: singular 4x4 transform matrix");
        if (piv != col)
            for (int c = 0; c < 8; ++c) std::swap(a[col][c], a[piv][c]);
        const double inv_p = 1.0 / a[col][col];
        for (int c = 0; c < 8; ++c) a[col][c] *= inv_p;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out[r * 4 + c] = a[r][4 + c];
}

// Blender's sensor model, as the reference reimplements it: a 32 mm sensor with the focal
// length recovered from the horizontal FOV.
static float focal_pixels(float camera_angle_x, int resolution) {
    const float focal = 16.0f / std::tan(camera_angle_x * 0.5f);
    return focal * (float)resolution / 32.0f;
}

CameraParams pixal3d_camera(float camera_angle_x, float mesh_scale,
                            int image_resolution, int extend_pixel) {
    if (!std::isfinite(camera_angle_x) || camera_angle_x <= 0 || camera_angle_x >= PI ||
        !std::isfinite(mesh_scale) || mesh_scale <= 0 || image_resolution <= 0 || extend_pixel < 0)
        throw std::invalid_argument("pixal3d: invalid camera parameters");
    CameraParams cam;
    cam.camera_angle_x = camera_angle_x;
    cam.mesh_scale     = mesh_scale;
    // Reference: the grid corner (-1, 0, 0) maps through the same rotation as every other grid
    // point, giving world x = -0.5/mesh_scale, and is required to land on the left image border
    // (target x = -extend_pixel). Solving the perspective divide for the camera distance:
    //   distance = f_pixels * x_world / x_ndc  with  x_ndc = -extend_pixel - resolution/2
    const float f_px = focal_pixels(camera_angle_x, image_resolution);
    const float x_world = -0.5f / mesh_scale;
    const float x_ndc   = -(float)extend_pixel - (float)image_resolution * 0.5f;
    cam.distance = f_px * x_world / x_ndc;
    if (!std::isfinite(cam.distance) || cam.distance <= 0)
        throw std::invalid_argument("pixal3d: camera distance is not finite and positive");
    return cam;
}

ViewCamera pixal3d_view_from_azel(float az_deg, float el_deg, float camera_angle_x, float distance) {
    if (!std::isfinite(az_deg) || !std::isfinite(el_deg) ||
        !std::isfinite(camera_angle_x) || camera_angle_x <= 0.0f || camera_angle_x >= (float)PI ||
        !std::isfinite(distance) || distance <= 0.0f)
        throw std::invalid_argument("pixal3d: invalid view az/el camera parameters");
    const double az = (double)az_deg * PI / 180.0;
    const double el = (double)el_deg * PI / 180.0;
    const double ce = std::cos(el), se = std::sin(el);
    const double sa = std::sin(az), ca = std::cos(az);
    // Position in Blender Z-up world: az=0 -> (0,-d,0), az=90 -> (+d,0,0), el=+90 -> (0,0,+d).
    const double p[3] = { (double)distance * ce * sa, -(double)distance * ce * ca, (double)distance * se };
    const double f[3] = { -ce * sa, ce * ca, -se };
    const std::array<double, 3> up_w = (std::fabs(ce) >= 1e-4) ? std::array<double, 3>{0.0, 0.0, 1.0}
                                                               : std::array<double, 3>{0.0, 1.0, 0.0};
    double r[3] = {
        f[1] * up_w[2] - f[2] * up_w[1],
        f[2] * up_w[0] - f[0] * up_w[2],
        f[0] * up_w[1] - f[1] * up_w[0]
    };
    const double rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (rn < 1e-12) throw std::invalid_argument("pixal3d: degenerate right vector");
    r[0] /= rn; r[1] /= rn; r[2] /= rn;
    const double u[3] = {
        r[1] * f[2] - r[2] * f[1],
        r[2] * f[0] - r[0] * f[2],
        r[0] * f[1] - r[1] * f[0]
    };
    ViewCamera vc;
    vc.camera_angle_x = camera_angle_x;
    vc.distance = distance;
    // Columns [r, u, -f, p] in row-major order.
    vc.c2w[0]  = (float)r[0];  vc.c2w[1]  = (float)u[0];  vc.c2w[2]  = (float)(-f[0]); vc.c2w[3]  = (float)p[0];
    vc.c2w[4]  = (float)r[1];  vc.c2w[5]  = (float)u[1];  vc.c2w[6]  = (float)(-f[1]); vc.c2w[7]  = (float)p[1];
    vc.c2w[8]  = (float)r[2];  vc.c2w[9]  = (float)u[2];  vc.c2w[10] = (float)(-f[2]); vc.c2w[11] = (float)p[2];
    vc.c2w[12] = 0.0f;         vc.c2w[13] = 0.0f;         vc.c2w[14] = 0.0f;           vc.c2w[15] = 1.0f;
    return vc;
}

void pixal3d_relative_w2c(const std::vector<ViewCamera>& views,
                          std::vector<std::array<float, 16>>& out_w2c) {
    if (views.empty()) throw std::invalid_argument("pixal3d: empty views list");
    const double d0 = views[0].distance > 0.0f
        ? (double)views[0].distance
        : std::sqrt((double)views[0].c2w[3] * views[0].c2w[3] +
                    (double)views[0].c2w[7] * views[0].c2w[7] +
                    (double)views[0].c2w[11] * views[0].c2w[11]);
    if (!std::isfinite(d0) || d0 <= 0.0)
        throw std::invalid_argument("pixal3d: view 0 has invalid camera distance");
    const double F[16] = {
        1, 0,  0,   0,
        0, 0, -1, -d0,
        0, 1,  0,   0,
        0, 0,  0,   1
    };
    double C0[16], inv_C0[16];
    for (int i = 0; i < 16; ++i) C0[i] = (double)views[0].c2w[i];
    mat4_inv(C0, inv_C0);

    out_w2c.resize(views.size());
    for (size_t v = 0; v < views.size(); ++v) {
        double Ci[16], rel[16], calc[16], w2c[16];
        for (int i = 0; i < 16; ++i) Ci[i] = (double)views[v].c2w[i];
        mat4_mul(inv_C0, Ci, rel);
        mat4_mul(F, rel, calc);
        mat4_inv(calc, w2c);
        for (int i = 0; i < 16; ++i) out_w2c[v][i] = (float)w2c[i];
    }
}

void pixal3d_project_cell(int R, int cx, int cy, int cz, const CameraParams& cam,
                          int image_resolution, float& px, float& py) {
    const float den = R > 1 ? (float)(R - 1) : 1.0f;
    const float gx = -1.0f + 2.0f * (float)cx / den;
    const float gy = -1.0f + 2.0f * (float)cy / den;
    const float gz = -1.0f + 2.0f * (float)cz / den;
    // ProjGrid rotates the grid into Blender axes with [[1,0,0],[0,0,-1],[0,1,0]] and halves it
    // by mesh_scale; the frontal view matrix then reduces the world->camera transform to
    // x_cam = wx, y_cam = wz, z_cam = -wy - distance.
    const float s = 1.0f / (2.0f * cam.mesh_scale);
    const float wx = gx * s, wy = -gz * s, wz = gy * s;
    const float depth = wy + cam.distance;
    const float f_px  = focal_pixels(cam.camera_angle_x, image_resolution);
    const float inv   = 1.0f / (depth + 1e-8f);
    px = f_px * wx * inv + (float)image_resolution * 0.5f;
    py = -f_px * wz * inv + (float)image_resolution * 0.5f;   // image y grows downward
    if (!std::isfinite(px) || !std::isfinite(py))
        throw std::invalid_argument("pixal3d: camera projects a cell to non-finite coordinates");
}

void pixal3d_project_cell_mat(int R, int cx, int cy, int cz, const float w2c[16],
                              float camera_angle_x, float mesh_scale,
                              int image_resolution, float& px, float& py) {
    const float den = R > 1 ? (float)(R - 1) : 1.0f;
    const float gx = -1.0f + 2.0f * (float)cx / den;
    const float gy = -1.0f + 2.0f * (float)cy / den;
    const float gz = -1.0f + 2.0f * (float)cz / den;
    const float s = 1.0f / (2.0f * mesh_scale);
    const float wx = gx * s, wy = -gz * s, wz = gy * s;
    const float x_cam = w2c[0] * wx + w2c[1] * wy + w2c[2]  * wz + w2c[3];
    const float y_cam = w2c[4] * wx + w2c[5] * wy + w2c[6]  * wz + w2c[7];
    const float z_cam = w2c[8] * wx + w2c[9] * wy + w2c[10] * wz + w2c[11];
    const float depth = -z_cam;
    const float f_px  = focal_pixels(camera_angle_x, image_resolution);
    const float inv   = 1.0f / (depth + 1e-8f);
    px = f_px * x_cam * inv + (float)image_resolution * 0.5f;
    py = -f_px * y_cam * inv + (float)image_resolution * 0.5f;
    if (!std::isfinite(px) || !std::isfinite(py))
        throw std::invalid_argument("pixal3d: camera projects a cell to non-finite coordinates");
}

namespace {
struct MiniJson {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<MiniJson> arr;
    std::map<std::string, MiniJson> obj;
};

struct JsonParser {
    const std::string& src;
    size_t pos = 0;
    void ws() { while (pos < src.size() && std::isspace((unsigned char)src[pos])) ++pos; }
    bool consume(char ch) { ws(); if (pos < src.size() && src[pos] == ch) { ++pos; return true; } return false; }
    std::string parse_string() {
        ws();
        if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("expected '\"'");
        ++pos;
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("truncated escape");
                char e = src[pos++];
                if      (e == '"')  out.push_back('"');
                else if (e == '\\') out.push_back('\\');
                else if (e == '/')  out.push_back('/');
                else if (e == 'b')  out.push_back('\b');
                else if (e == 'f')  out.push_back('\f');
                else if (e == 'n')  out.push_back('\n');
                else if (e == 'r')  out.push_back('\r');
                else if (e == 't')  out.push_back('\t');
                else throw std::runtime_error("unsupported JSON escape");
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string");
    }
    MiniJson parse_value() {
        ws();
        if (pos >= src.size()) throw std::runtime_error("unexpected EOF");
        char c = src[pos];
        MiniJson v;
        if (c == '{') {
            v.type = MiniJson::Object; ++pos;
            if (consume('}')) return v;
            for (;;) {
                std::string k = parse_string();
                if (!consume(':')) throw std::runtime_error("expected ':'");
                v.obj[k] = parse_value();
                if (consume('}')) break;
                if (!consume(',')) throw std::runtime_error("expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            v.type = MiniJson::Array; ++pos;
            if (consume(']')) return v;
            for (;;) {
                v.arr.push_back(parse_value());
                if (consume(']')) break;
                if (!consume(',')) throw std::runtime_error("expected ',' or ']'");
            }
            return v;
        }
        if (c == '"') { v.type = MiniJson::String; v.s = parse_string(); return v; }
        if (c == 't' && src.compare(pos, 4, "true") == 0)  { v.type = MiniJson::Bool; v.b = true;  pos += 4; return v; }
        if (c == 'f' && src.compare(pos, 5, "false") == 0) { v.type = MiniJson::Bool; v.b = false; pos += 5; return v; }
        if (c == 'n' && src.compare(pos, 4, "null") == 0)  { v.type = MiniJson::Null; pos += 4; return v; }
        char* end = nullptr;
        v.n = std::strtod(src.c_str() + pos, &end);
        if (end == src.c_str() + pos || !std::isfinite(v.n)) throw std::runtime_error("invalid number");
        v.type = MiniJson::Number;
        pos = (size_t)(end - src.c_str());
        return v;
    }
};
} // namespace

bool pixal3d_load_views_json(const std::string& json_path, ViewsJsonBundle& out, std::string& error) {
    std::ifstream fh(json_path, std::ios::binary);
    if (!fh) { error = "cannot open views json: " + json_path; return false; }
    std::ostringstream ss; ss << fh.rdbuf();
    const std::string text = ss.str();

    MiniJson root;
    try {
        JsonParser jp{text};
        root = jp.parse_value();
        jp.ws();
        if (jp.pos != text.size()) throw std::runtime_error("trailing content");
    } catch (const std::exception& e) {
        error = "invalid views json (" + json_path + "): " + e.what();
        return false;
    }
    if (root.type != MiniJson::Object) { error = "views json root must be an object"; return false; }

    bool has_top_fov = false;
    double top_fov = 0.0;
    if (auto it = root.obj.find("camera_angle_x"); it != root.obj.end() && it->second.type == MiniJson::Number) {
        has_top_fov = true; top_fov = it->second.n;
    }
    float mesh_scale = 1.0f;
    if (auto it = root.obj.find("mesh_scale"); it != root.obj.end() && it->second.type == MiniJson::Number) {
        mesh_scale = (float)it->second.n;
    }
    if (!std::isfinite(mesh_scale) || mesh_scale <= 0.0f) {
        error = "views json mesh_scale must be finite and positive";
        return false;
    }
    auto fit = root.obj.find("frames");
    if (fit == root.obj.end() || fit->second.type != MiniJson::Array || fit->second.arr.empty()) {
        error = "views json must contain a non-empty 'frames' array";
        return false;
    }

    // Parent directory of json_path for relative file_path resolution.
    std::string dir;
    const size_t sep = json_path.find_last_of("/\\");
    if (sep != std::string::npos) dir = json_path.substr(0, sep + 1);

    ViewsJsonBundle bundle;
    bundle.mesh_scale = mesh_scale;
    for (size_t i = 0; i < fit->second.arr.size(); ++i) {
        const MiniJson& fr = fit->second.arr[i];
        if (fr.type != MiniJson::Object) { error = "frame " + std::to_string(i) + " must be an object"; return false; }
        auto pit = fr.obj.find("file_path");
        if (pit == fr.obj.end() || pit->second.type != MiniJson::String || pit->second.s.empty()) {
            error = "frame " + std::to_string(i) + " missing 'file_path'";
            return false;
        }
        std::string fp = pit->second.s;
        const bool is_abs = (fp.size() >= 2 && fp[1] == ':') || (!fp.empty() && (fp[0] == '/' || fp[0] == '\\'));
        if (!is_abs) fp = dir + fp;

        double fov = top_fov;
        bool have_fov = has_top_fov;
        if (auto cit = fr.obj.find("camera_angle_x"); cit != fr.obj.end() && cit->second.type == MiniJson::Number) {
            fov = cit->second.n; have_fov = true;
        }
        if (!have_fov || !std::isfinite(fov) || fov <= 0.0 || fov >= PI) {
            error = "frame " + std::to_string(i) + " missing valid 'camera_angle_x'";
            return false;
        }

        auto mit = fr.obj.find("transform_matrix");
        if (mit == fr.obj.end() || mit->second.type != MiniJson::Array || mit->second.arr.size() != 4) {
            error = "frame " + std::to_string(i) + " missing 4x4 'transform_matrix'";
            return false;
        }
        ViewCamera vc;
        vc.camera_angle_x = (float)fov;
        for (int r = 0; r < 4; ++r) {
            const MiniJson& row = mit->second.arr[r];
            if (row.type != MiniJson::Array || row.arr.size() != 4) {
                error = "frame " + std::to_string(i) + " transform_matrix row must have 4 numbers";
                return false;
            }
            for (int c = 0; c < 4; ++c) {
                if (row.arr[c].type != MiniJson::Number) {
                    error = "frame " + std::to_string(i) + " transform_matrix entry must be a number";
                    return false;
                }
                vc.c2w[r * 4 + c] = (float)row.arr[c].n;
            }
        }
        vc.distance = (float)std::sqrt((double)vc.c2w[3] * vc.c2w[3] +
                                       (double)vc.c2w[7] * vc.c2w[7] +
                                       (double)vc.c2w[11] * vc.c2w[11]);
        if (!std::isfinite(vc.distance) || vc.distance <= 0.0f) {
            error = "frame " + std::to_string(i) + " has invalid camera distance";
            return false;
        }
        bundle.image_paths.push_back(std::move(fp));
        bundle.cameras.push_back(vc);
    }
    out = std::move(bundle);
    return true;
}

// Bilinear sample of a channel-major [C, Hf*Wf] map at a pixel position expressed in the
// `S`-sized image frame. Mirrors F.grid_sample(align_corners=False, padding_mode="border").
static void sample_bilinear(const float* map, int Hf, int Wf, int C, int S,
                            float px, float py, float* dst) {
    float gx = (px + 0.5f) * (float)Wf / (float)S - 0.5f;
    float gy = (py + 0.5f) * (float)Hf / (float)S - 0.5f;
    gx = std::min(std::max(gx, 0.0f), (float)Wf - 1.0f);
    gy = std::min(std::max(gy, 0.0f), (float)Hf - 1.0f);
    const int x0 = (int)std::floor(gx), y0 = (int)std::floor(gy);
    const int x1 = std::min(x0 + 1, Wf - 1), y1 = std::min(y0 + 1, Hf - 1);
    const float ax = gx - x0, ay = gy - y0;
    const float w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay);
    const float w01 = (1 - ax) * ay,       w11 = ax * ay;
    const float* p00 = map + (size_t)C * ((size_t)y0 * Wf + x0);
    const float* p10 = map + (size_t)C * ((size_t)y0 * Wf + x1);
    const float* p01 = map + (size_t)C * ((size_t)y1 * Wf + x0);
    const float* p11 = map + (size_t)C * ((size_t)y1 * Wf + x1);
    for (int j = 0; j < C; ++j)
        dst[j] = w00 * p00[j] + w10 * p10[j] + w01 * p01[j] + w11 * p11[j];
}

double pixal3d_cross_res_agreement(const std::vector<float>& dino_a, int Sa,
                                   const std::vector<float>& dino_b, int Sb,
                                   int grid_res, const CameraParams& cam,
                                   const std::vector<std::array<int, 3>>& coords) {
    if (coords.empty()) return 0.0;
    const int Ha = Sa / PATCH, Hb = Sb / PATCH;
    const float* pa = dino_a.data() + (size_t)D_DINO * N_GLOBAL;
    const float* pb = dino_b.data() + (size_t)D_DINO * N_GLOBAL;
    std::vector<float> va(D_DINO), vb(D_DINO);
    double acc = 0;
    // Every 37th point: the figure is a mean over thousands of samples either way, and the full
    // sweep would cost more than the flow step it is diagnosing.
    size_t n = 0;
    for (size_t t = 0; t < coords.size(); t += 37, ++n) {
        float xa, ya, xb, yb;
        pixal3d_project_cell(grid_res, coords[t][0], coords[t][1], coords[t][2], cam, Sa, xa, ya);
        pixal3d_project_cell(grid_res, coords[t][0], coords[t][1], coords[t][2], cam, Sb, xb, yb);
        sample_bilinear(pa, Ha, Ha, D_DINO, Sa, xa, ya, va.data());
        sample_bilinear(pb, Hb, Hb, D_DINO, Sb, xb, yb, vb.data());
        double d = 0, na = 0, nb = 0;
        for (int c = 0; c < D_DINO; ++c) { d += (double)va[c]*vb[c]; na += (double)va[c]*va[c]; nb += (double)vb[c]*vb[c]; }
        if (na > 0 && nb > 0) acc += d / std::sqrt(na * nb);
    }
    return n ? acc / (double)n : 0.0;
}

// The projection conditioning has no runtime failure mode: a wrong camera, a wrong grid or a
// broken upsampler all produce finite numbers and a plausible-looking mesh silhouette, with the
// damage showing up only as high-frequency noise in the generated surface. These three figures
// separate those causes.
//   - coverage: how many grid cells land inside the frame. The cube's corners legitimately fall
//     outside (the object is inscribed in it), but a badly wrong camera collapses this.
//   - the two halves of a 2048-channel vector: the low-resolution DINOv3 samples and the
//     NAF-upsampled ones describe the SAME points at different detail, so they must share a
//     scale and correlate strongly. A broken upsampler shows up here and nowhere else.
static void proj_stats(const ProjCond& pc, size_t N, const std::vector<float>& pts, int S) {
    if (N == 0) return;
    size_t inside = 0;
    for (size_t t = 0; t < N; ++t)
        if (pts[2*t] >= 0 && pts[2*t] < S && pts[2*t+1] >= 0 && pts[2*t+1] < S) ++inside;

    auto half = [&](int off, double& mean, double& sd) {
        double s = 0, s2 = 0;
        for (size_t t = 0; t < N; ++t)
            for (int c = 0; c < D_DINO; ++c) {
                const double v = pc.proj[(size_t)pc.proj_ch * t + off + c];
                s += v; s2 += v * v;
            }
        const double n = (double)N * D_DINO;
        mean = s / n; sd = std::sqrt(std::max(0.0, s2 / n - mean * mean));
    };
    double lm, ls;
    half(0, lm, ls);
    printf("      [stats] proj: %.0f%% of cells inside frame; lr mean=%.3f std=%.3f",
           100.0 * (double)inside / (double)N, lm, ls);
    if (pc.proj_ch == 2 * D_DINO) {
        double hm, hs;
        half(D_DINO, hm, hs);
        double dot = 0, nl = 0, nh = 0;
        for (size_t t = 0; t < N; ++t) {
            const float* p = &pc.proj[(size_t)pc.proj_ch * t];
            double d = 0, a = 0, b = 0;
            for (int c = 0; c < D_DINO; ++c) {
                d += (double)p[c] * p[D_DINO + c];
                a += (double)p[c] * p[c];
                b += (double)p[D_DINO + c] * p[D_DINO + c];
            }
            dot += d; nl += a; nh += b;
        }
        const double cs = (nl > 0 && nh > 0) ? dot / std::sqrt(nl * nh) : 0.0;
        printf("; hr mean=%.3f std=%.3f; cos(lr,hr)=%.3f", hm, hs, cs);
    }
    printf("\n");
}

ProjCond pixal3d_proj_cond(const std::vector<float>& dino, int S, int grid_res, int proj_ch,
                           const CameraParams& cam,
                           const std::vector<std::array<int, 3>>* coords,
                           const Model* naf, const std::vector<float>* img01, int naf_out) {
    if (proj_ch != D_DINO && proj_ch != 2 * D_DINO)
        throw std::runtime_error("pixal3d: unsupported proj_in_channels");
    const int Hp = S / PATCH;
    const size_t ntok = dino.size() / D_DINO;
    if (ntok != (size_t)N_GLOBAL + (size_t)Hp * Hp)
        throw std::runtime_error("pixal3d: DINOv3 token count does not match the image size");

    ProjCond out;
    out.n_global = N_GLOBAL;
    out.global.assign(dino.begin(), dino.begin() + (size_t)D_DINO * N_GLOBAL);

    // The DINOv3 output is channel-major per token and the patch tokens are row-major over the
    // patch grid, which is exactly the [C, Hf*Wf] layout the samplers want — no repacking, just
    // skip the global tokens.
    const float* patches = dino.data() + (size_t)D_DINO * N_GLOBAL;

    const size_t N = coords ? coords->size() : (size_t)grid_res * grid_res * grid_res;
    std::vector<float> pts(2 * N);
    for (size_t t = 0; t < N; ++t) {
        int cx, cy, cz;
        if (coords) { cx = (*coords)[t][0]; cy = (*coords)[t][1]; cz = (*coords)[t][2]; }
        else {
            const int R = grid_res;
            cx = (int)(t / ((size_t)R * R)); cy = (int)((t / R) % R); cz = (int)(t % R);
        }
        pixal3d_project_cell(grid_res, cx, cy, cz, cam, S, pts[2 * t], pts[2 * t + 1]);
    }

    out.proj_ch = proj_ch;
    out.proj.assign((size_t)proj_ch * N, 0.0f);

    for (size_t t = 0; t < N; ++t)
        sample_bilinear(patches, Hp, Hp, D_DINO, S, pts[2 * t], pts[2 * t + 1],
                        &out.proj[(size_t)proj_ch * t]);

    if (proj_ch == 2 * D_DINO) {
        if (naf) {
            if (!img01) throw std::runtime_error("pixal3d: NAF upsampling needs the raw [0,1] guide");
            std::vector<float> hr = naf_sample(*naf, *img01, S, patches, Hp, Hp, D_DINO, naf_out, pts);
            for (size_t t = 0; t < N; ++t)
                std::copy(hr.begin() + (size_t)D_DINO * t, hr.begin() + (size_t)D_DINO * (t + 1),
                          out.proj.begin() + (size_t)proj_ch * t + D_DINO);
        } else {
            // --no-naf: repeat the low-resolution samples in place of the upsampled branch. The
            // stage runs and stays roughly on-distribution, but every high-frequency cue the
            // second branch was trained to carry is gone.
            for (size_t t = 0; t < N; ++t)
                std::copy(out.proj.begin() + (size_t)proj_ch * t,
                          out.proj.begin() + (size_t)proj_ch * t + D_DINO,
                          out.proj.begin() + (size_t)proj_ch * t + D_DINO);
        }
    }

    proj_stats(out, N, pts, S);
    return out;
}

ProjCond pixal3d_proj_cond_mv(const std::vector<const std::vector<float>*>& dinos,
                              int S, int grid_res, int proj_ch,
                              const std::vector<ViewCamera>& views, float mesh_scale,
                              const std::vector<std::array<int, 3>>* coords,
                              const Model* naf,
                              const std::vector<const std::vector<float>*>* img01s,
                              int naf_out) {
    if (proj_ch != D_DINO && proj_ch != 2 * D_DINO)
        throw std::runtime_error("pixal3d-mv: unsupported proj_in_channels");
    const size_t V = dinos.size();
    if (V == 0 || views.size() != V)
        throw std::runtime_error("pixal3d-mv: view count mismatch");
    const int Hp = S / PATCH;
    const size_t expected_tok = (size_t)N_GLOBAL + (size_t)Hp * Hp;
    for (size_t v = 0; v < V; ++v) {
        if (!dinos[v] || dinos[v]->size() / D_DINO != expected_tok)
            throw std::runtime_error("pixal3d-mv: DINOv3 token count does not match image size");
    }
    if (proj_ch == 2 * D_DINO && naf && (!img01s || img01s->size() != V))
        throw std::runtime_error("pixal3d-mv: NAF upsampling needs raw [0,1] guides for all views");

    std::vector<std::array<float, 16>> w2cs;
    pixal3d_relative_w2c(views, w2cs);

    const size_t N = coords ? coords->size() : (size_t)grid_res * grid_res * grid_res;
    ProjCond out;
    out.n_global = N_GLOBAL;
    out.global.assign((size_t)D_DINO * N_GLOBAL, 0.0f);
    for (size_t v = 0; v < V; ++v) {
        const std::vector<float>& dn = *dinos[v];
        for (size_t i = 0; i < out.global.size(); ++i) out.global[i] += dn[i];
    }
    const float inv_v = 1.0f / (float)V;
    for (float& x : out.global) x *= inv_v;

    out.proj_ch = proj_ch;
    out.proj.assign((size_t)proj_ch * N, 0.0f);

    std::vector<float> pts(2 * N);
    std::vector<float> tmp(D_DINO);
    const auto t_mv_start = std::chrono::steady_clock::now();
    for (size_t v = 0; v < V; ++v) {
        const float* patches = dinos[v]->data() + (size_t)D_DINO * N_GLOBAL;
        size_t inside = 0;
        for (size_t t = 0; t < N; ++t) {
            int cx, cy, cz;
            if (coords) { cx = (*coords)[t][0]; cy = (*coords)[t][1]; cz = (*coords)[t][2]; }
            else {
                const int R = grid_res;
                cx = (int)(t / ((size_t)R * R)); cy = (int)((t / R) % R); cz = (int)(t % R);
            }
            pixal3d_project_cell_mat(grid_res, cx, cy, cz, w2cs[v].data(),
                                     views[v].camera_angle_x, mesh_scale, S,
                                     pts[2 * t], pts[2 * t + 1]);
            if (pts[2 * t] >= 0 && pts[2 * t] < S && pts[2 * t + 1] >= 0 && pts[2 * t + 1] < S) ++inside;
        }
        printf("      [mv-proj] view %zu/%zu: %.0f%% of cells inside frame\n",
               v + 1, V, N ? 100.0 * (double)inside / (double)N : 0.0);

        for (size_t t = 0; t < N; ++t) {
            sample_bilinear(patches, Hp, Hp, D_DINO, S, pts[2 * t], pts[2 * t + 1], tmp.data());
            float* dst = &out.proj[(size_t)proj_ch * t];
            for (int c = 0; c < D_DINO; ++c) dst[c] += tmp[c];
        }
        if (proj_ch == 2 * D_DINO) {
            if (naf) {
                std::vector<float> hr = naf_sample(*naf, *(*img01s)[v], S, patches, Hp, Hp, D_DINO, naf_out, pts);
                for (size_t t = 0; t < N; ++t) {
                    float* dst = &out.proj[(size_t)proj_ch * t + D_DINO];
                    const float* src = &hr[(size_t)D_DINO * t];
                    for (int c = 0; c < D_DINO; ++c) dst[c] += src[c];
                }
            } else {
                for (size_t t = 0; t < N; ++t) {
                    float* dst_lr = &out.proj[(size_t)proj_ch * t];
                    float* dst_hr = dst_lr + D_DINO;
                    // Copy the same per-view LR contribution accumulated above.
                    sample_bilinear(patches, Hp, Hp, D_DINO, S, pts[2 * t], pts[2 * t + 1], tmp.data());
                    for (int c = 0; c < D_DINO; ++c) dst_hr[c] += tmp[c];
                }
            }
        }
    }

    for (float& x : out.proj) x *= inv_v;
    const double mv_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mv_start).count();
    printf("      [mv-proj] done in %.2fs\n", mv_sec);
    // Note: pts holds last view's projections; report fused LR/HR stats cleanly.
    proj_stats(out, N, pts, S);
    return out;
}

} // namespace trellis
