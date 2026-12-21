// Golden-value check for the Pixal3D view-aligned projection camera (single-view + multi-view).
//
// The expected numbers come from the reference implementation transcribed literally out of
// Pixal3D (ProjGrid.forward + project_points_to_image_batch + compute_relative_calc_mat in
// pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py, distance_from_fov in
// inference.py) and evaluated in double precision. Everything downstream — which DINOv3 patch a
// DiT token reads, and therefore whether the generated geometry lands on the silhouette — hangs
// off these functions, and none has a runtime signal when subtly wrong.
//
//   trellis-test-pixal3d
#include "pixal3d.h"
#include "trellis_args.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {

struct Golden { int R, res, tok; double x, y; };

// camera_angle_x = Pixal3D's default, mesh_scale 1, distance derived at 512 with extend_pixel 0.
constexpr double CAX      = 0.8575560450553894;
constexpr double DISTANCE = 1.093750014;

const Golden kGolden[] = {
    { 16,  512,      0,   80.313726,  431.686274 },
    { 16,  512,      1,   72.643930,  439.356070 },
    { 16,  512,     16,   80.313726,  408.261438 },
    { 16,  512,    256,  103.738562,  431.686274 },
    { 16,  512,   4095,  727.578934, -215.578934 },
    { 16,  512,   2055,  272.561922,  504.428833 },
    { 32,  512,      0,   80.313726,  431.686274 },
    { 32,  512,      1,   76.684313,  435.315687 },
    { 32,  512,     32,   80.313726,  420.351676 },
    { 32,  512,   1024,   91.648324,  431.686274 },
    { 32,  512,  32767,  727.578934, -215.578934 },
    { 32,  512,  16391,  262.602800,  460.686808 },
    { 64, 1024,      0,  160.627452,  863.372548 },
    { 64, 1024,      1,  157.092739,  866.907261 },
    { 64, 1024,     64,  160.627452,  852.217864 },
    { 64, 1024,   4096,  171.782136,  863.372548 },
    { 64, 1024, 262143, 1455.157869, -431.157869 },
    { 64, 1024, 131079,  517.995316,  889.704917 },
};

// Official Pixal3D assets/mv_images/example/transforms.json fixture (CI-safe inline copy).
const char* kExampleTransformsJson = R"JSON({
  "camera_angle_x": 0.3490658503988659,
  "mesh_scale": 1.0,
  "frames": [
    {
      "file_path": "view00_azim000.png",
      "name": "azim000",
      "transform_matrix": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -3.1192049980163574],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    },
    {
      "file_path": "view01_azim090.png",
      "name": "azim090",
      "transform_matrix": [
        [0.0, 0.0, 1.0, 3.1192049980163574],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    },
    {
      "file_path": "view02_azim180.png",
      "name": "azim180",
      "transform_matrix": [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 3.1192049980163574],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    },
    {
      "file_path": "view03_azim270.png",
      "name": "azim270",
      "transform_matrix": [
        [0.0, 0.0, -1.0, -3.1192049980163574],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    }
  ]
})JSON";

} // namespace

int main() {
    int bad = 0;

    trellis::CameraParams cam = trellis::pixal3d_camera((float)CAX, 1.0f, 512, 0);
    const double dd = std::fabs(cam.distance - DISTANCE);
    printf("distance %.9f (expected %.9f, delta %.2e)\n", cam.distance, DISTANCE, dd);
    if (dd > 1e-5) { printf("  FAIL: camera distance\n"); ++bad; }

    for (const Golden& g : kGolden) {
        const int cx = g.tok / (g.R * g.R), cy = (g.tok / g.R) % g.R, cz = g.tok % g.R;
        float px = 0, py = 0;
        trellis::pixal3d_project_cell(g.R, cx, cy, cz, cam, g.res, px, py);
        const double ex = std::fabs(px - g.x), ey = std::fabs(py - g.y);
        // f32 across a perspective divide at ~1e3 pixel magnitudes: 1e-3 px is the noise floor.
        const bool ok = ex < 2e-3 && ey < 2e-3;
        printf("R=%3d res=%4d tok=%7d  x=%12.6f/%12.6f  y=%12.6f/%12.6f  %s\n",
               g.R, g.res, g.tok, (double)px, g.x, (double)py, g.y, ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }

    // Scale invariance between 512 and 1024.
    for (int tok = 0; tok < 4096; tok += 373) {
        const int cx = tok / 256, cy = (tok / 16) % 16, cz = tok % 16;
        float a[2], b[2];
        trellis::pixal3d_project_cell(16, cx, cy, cz, cam,  512, a[0], a[1]);
        trellis::pixal3d_project_cell(16, cx, cy, cz, cam, 1024, b[0], b[1]);
        for (int k = 0; k < 2; ++k) {
            const double lhs = (b[k] - 512.0), rhs = 2.0 * (a[k] - 256.0);
            if (std::fabs(lhs - rhs) > 2e-3) {
                printf("  FAIL: scale invariance at tok=%d axis=%d (%.6f vs %.6f)\n", tok, k, lhs, rhs);
                ++bad;
            }
        }
    }

    for (float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        try { (void)trellis::pixal3d_camera((float)CAX, scale); ++bad; }
        catch (const std::invalid_argument&) {}
    }
    trellis::TrellisParams params;
    std::string error;
    for (const char* value : {"", "0", "-1", "nan", "inf", "1e100", "2junk"}) {
        if (trellis::parse_camera_arg("mesh-scale", value, params, error)) ++bad;
        if (trellis::parse_camera_arg("fov", value, params, error)) ++bad;
        if (trellis::parse_camera_arg("distance", value, params, error)) ++bad;
    }
    if (trellis::parse_camera_arg("fov", "180", params, error)) ++bad;
    for (const char* value : {"-1", "1.5", "nan", "2147483648", "bad"})
        if (trellis::parse_camera_arg("extend-pixel", value, params, error)) ++bad;
    if (!trellis::parse_camera_arg("mesh-scale", "1.5", params, error) || params.mesh_scale != 1.5f) ++bad;
    if (!trellis::parse_camera_arg("fov", "49.13", params, error)) ++bad;
    if (!trellis::parse_camera_arg("extend-pixel", "0", params, error)) ++bad;
    if (!trellis::parse_camera_arg("distance", "3.1192", params, error)) ++bad;

    // ---- Multi-view golden checks (inline temp transforms.json + az/el) ----
    const auto tmp_json = std::filesystem::temp_directory_path() / "trellis_test_pixal3d_transforms.json";
    {
        std::ofstream ofs(tmp_json, std::ios::binary);
        ofs << kExampleTransformsJson;
    }
    struct TempCleanup {
        std::filesystem::path p;
        ~TempCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp_json};

    trellis::ViewsJsonBundle bundle;
    if (!trellis::pixal3d_load_views_json(tmp_json.string(), bundle, error)) {
        printf("  FAIL: pixal3d_load_views_json: %s\n", error.c_str());
        ++bad;
    } else {
        if (bundle.cameras.size() != 4 || std::fabs(bundle.mesh_scale - 1.0f) > 1e-6f) {
            printf("  FAIL: bundle size=%zu scale=%f\n", bundle.cameras.size(), bundle.mesh_scale);
            ++bad;
        }
        const float azs[4] = { 0.0f, 90.0f, 180.0f, 270.0f };
        for (int i = 0; i < 4; ++i) {
            const trellis::ViewCamera gen = trellis::pixal3d_view_from_azel(
                azs[i], 0.0f, bundle.cameras[i].camera_angle_x, bundle.cameras[i].distance);
            double max_d = 0.0;
            for (int k = 0; k < 16; ++k)
                max_d = std::max(max_d, (double)std::fabs(gen.c2w[k] - bundle.cameras[i].c2w[k]));
            if (max_d > 1e-5) {
                printf("  FAIL: az=%.0f matrix mismatch max_d=%.2e\n", azs[i], max_d);
                ++bad;
            }
        }
        std::vector<std::array<float, 16>> w2cs;
        trellis::pixal3d_relative_w2c(bundle.cameras, w2cs);
        struct MvGolden { int v, R, res, tok; double x, y; };
        const MvGolden kExGolden[] = {
            { 0, 16,  512,      0,     55.424440,    456.575560 },
            { 0, 16,  512,   2055,    271.351102,    486.266533 },
            { 0, 16,  512,   4095,    533.154354,    -21.154354 },
            { 0, 32,  512,  16391,    262.900724,    469.922432 },
            { 0, 64, 1024, 131079,    518.569154,    925.856695 },
            { 1, 16,  512,      0,    456.575560,    456.575560 },
            { 1, 16,  512,   2055,    271.682745,    491.241173 },
            { 1, 16,  512,   4095,    -21.154354,    -21.154354 },
            { 1, 32,  512,  16391,    384.287995,    489.936932 },
            { 1, 64, 1024, 131079,    874.943675,    978.641868 },
            { 2, 16,  512,      0,    533.154354,    533.154354 },
            { 2, 16,  512,   2055,    240.317255,    491.241173 },
            { 2, 16,  512,   4095,     55.424440,     55.424440 },
            { 2, 32,  512,  16391,    247.769135,    511.156819 },
            { 2, 64, 1024, 131079,    503.559509,   1043.750934 },
            { 3, 16,  512,      0,    -21.154354,    533.154354 },
            { 3, 16,  512,   2055,    240.648898,    486.266533 },
            { 3, 16,  512,   4095,    456.575560,     55.424440 },
            { 3, 32,  512,  16391,    129.031904,    487.530058 },
            { 3, 64, 1024, 131079,    150.898586,    976.273247 },
        };
        for (const MvGolden& g : kExGolden) {
            const int cx = g.tok / (g.R * g.R), cy = (g.tok / g.R) % g.R, cz = g.tok % g.R;
            float px = 0, py = 0;
            trellis::pixal3d_project_cell_mat(g.R, cx, cy, cz, w2cs[g.v].data(),
                                              bundle.cameras[g.v].camera_angle_x,
                                              bundle.mesh_scale, g.res, px, py);
            const double ex = std::fabs(px - g.x), ey = std::fabs(py - g.y);
            if (ex >= 2e-3 || ey >= 2e-3) {
                printf("  FAIL: mv v=%d R=%d res=%d tok=%d x=%.6f/%.6f y=%.6f/%.6f\n",
                       g.v, g.R, g.res, g.tok, (double)px, g.x, (double)py, g.y);
                ++bad;
            }
        }
        trellis::CameraParams cam0{ bundle.cameras[0].camera_angle_x, bundle.cameras[0].distance, bundle.mesh_scale };
        for (int tok : { 0, 2055, 4095 }) {
            const int cx = tok / 256, cy = (tok / 16) % 16, cz = tok % 16;
            float sx, sy, mx, my;
            trellis::pixal3d_project_cell(16, cx, cy, cz, cam0, 512, sx, sy);
            trellis::pixal3d_project_cell_mat(16, cx, cy, cz, w2cs[0].data(),
                                              cam0.camera_angle_x, cam0.mesh_scale, 512, mx, my);
            if (std::fabs(sx - mx) > 1e-4 || std::fabs(sy - my) > 1e-4) {
                printf("  FAIL: v0 parity tok=%d (%.5f,%.5f) vs (%.5f,%.5f)\n", tok, sx, sy, mx, my);
                ++bad;
            }
        }
        printf("mv example transforms.json golden checks: %s\n", bad ? "FAIL" : "ok");
    }
    // Synthetic 6-view + tilted elevation (45, 25).
    {
        constexpr float EX_CAX = 0.3490658503988659f;
        constexpr float EX_D   = 3.1192049980163574f;
        struct AzElGolden { float az, el; int R, res, tok; double x, y; };
        const AzElGolden kAzEl[] = {
            {   0.0f,  0.0f, 16,  512,      0,     55.424440,    456.575560 },
            {  45.0f,  0.0f, 16,  512,      0,    256.000000,    445.719007 },
            {  45.0f,  0.0f, 16,  512,   2055,    277.941738,    488.727272 },
            {  45.0f,  0.0f, 32,  512,  16391,    346.271671,    475.864782 },
            {  90.0f,  0.0f, 32,  512,  16391,    384.287995,    489.936932 },
            { 180.0f,  0.0f, 32,  512,  16391,    247.769135,    511.156819 },
            { 270.0f,  0.0f, 32,  512,  16391,    129.031904,    487.530058 },
            { 315.0f,  0.0f, 16,  512,      0,    -73.126065,    488.727272 },
            { 315.0f,  0.0f, 16,  512,   2055,    256.000000,    485.262436 },
            { 315.0f,  0.0f, 32,  512,  16391,    176.309064,    474.356254 },
            {  45.0f, 25.0f, 16,  512,      0,    256.000000,    312.415235 },
            {  45.0f, 25.0f, 16,  512,   2055,    276.549613,    453.540263 },
            {  45.0f, 25.0f, 32,  512,  16391,    341.256687,    412.167533 },
        };
        for (const AzElGolden& g : kAzEl) {
            std::vector<trellis::ViewCamera> vs = {
                trellis::pixal3d_view_from_azel(0.0f, 0.0f, EX_CAX, EX_D),
                trellis::pixal3d_view_from_azel(g.az, g.el, EX_CAX, EX_D),
            };
            std::vector<std::array<float, 16>> w2cs;
            trellis::pixal3d_relative_w2c(vs, w2cs);
            const int cx = g.tok / (g.R * g.R), cy = (g.tok / g.R) % g.R, cz = g.tok % g.R;
            float px = 0, py = 0;
            trellis::pixal3d_project_cell_mat(g.R, cx, cy, cz, w2cs[1].data(), EX_CAX, 1.0f, g.res, px, py);
            if (std::fabs(px - g.x) >= 2e-3 || std::fabs(py - g.y) >= 2e-3) {
                printf("  FAIL: az=%.0f el=%.0f R=%d tok=%d x=%.6f/%.6f y=%.6f/%.6f\n",
                       g.az, g.el, g.R, g.tok, (double)px, g.x, (double)py, g.y);
                ++bad;
            }
        }
        printf("mv az/el golden checks: %s\n", bad ? "FAIL" : "ok");
    }
    // resolve_views CLI policy checks for Pixal3D MV.
    {
        trellis::TrellisParams mp;
        std::vector<trellis::ViewSpec> vs;
        mp.family = trellis::ModelFamily::Pixal3D;
        mp.image = "f.png";
        mp.views.push_back(trellis::ViewSpec{ "r.png", 90.0f, 0.0f });
        if (!trellis::resolve_views(mp, vs, error) || vs.size() != 2) {
            printf("  FAIL: pixal3d multi-view should be accepted (%s)\n", error.c_str());
            ++bad;
        }
        mp.refine_mesh = "m.glb";
        if (trellis::resolve_views(mp, vs, error)) {
            printf("  FAIL: pixal3d + refine-mesh should still be rejected\n");
            ++bad;
        }
        trellis::TrellisParams jp;
        jp.family = trellis::ModelFamily::Pixal3D;
        jp.views_json = "transforms.json";
        if (!trellis::resolve_views(jp, vs, error)) {
            printf("  FAIL: pixal3d --views-json should be accepted (%s)\n", error.c_str());
            ++bad;
        }
    }

    printf(bad ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", bad);
    return bad ? 1 : 0;
}
