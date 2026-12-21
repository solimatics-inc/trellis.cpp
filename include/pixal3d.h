// Pixal3D view-aligned projection conditioning.
//
// Pixal3D keeps the TRELLIS.2 denoiser, sampler and decoders unchanged and swaps only how the
// image reaches the DiT. TRELLIS.2 cross-attends over all DINOv3 tokens; Pixal3D cross-attends
// over the 5 global tokens (cls + registers) only, and adds a PIXEL-ALIGNED term: every DiT
// token is a cell of a 3-D grid, that cell is projected into the image with a fixed frontal
// camera, and the DINOv3 feature map is sampled there. A per-block `proj_linear` maps the
// sampled vector into model space and adds it to the cross-attention output.
//
// Stages that set use_naf_upsample additionally sample a NAF-upsampled copy of the same feature
// map and concatenate it, which is why their proj_in_channels is 2048 rather than 1024.
#pragma once
#include <array>
#include <string>
#include <vector>

namespace trellis {
struct Model;

struct CameraParams {
    float camera_angle_x = 0.8575560450553894f;   // horizontal FOV in radians
    float distance       = 2.0f;                  // camera distance along the frontal axis
    float mesh_scale     = 1.0f;
};

// Per-view camera pose for native Pixal3D multi-view projection (Blender Z-up world,
// camera looks -Z with +Y up).
struct ViewCamera {
    float c2w[16] = {
        1, 0, 0, 0,
        0, 0, -1, -2,
        0, 1, 0, 0,
        0, 0, 0, 1
    };                                            // row-major 4x4 camera-to-world
    float camera_angle_x = 0.8575560450553894f;   // horizontal FOV in radians
    float distance       = 0.0f;                  // ||c2w[:3, 3]||
};

struct ViewsJsonBundle {
    float mesh_scale = 1.0f;
    std::vector<std::string> image_paths;         // resolved relative to transforms.json dir
    std::vector<ViewCamera>  cameras;
};

// The reference derives `distance` in closed form from the FOV by requiring the grid corner at
// x = -1 to project onto the image border (inference.py: distance_from_fov). Only the FOV is a
// free parameter — upstream estimates it with MoGe-2, we take it from --fov.
CameraParams pixal3d_camera(float camera_angle_x, float mesh_scale = 1.0f,
                            int image_resolution = 512, int extend_pixel = 0);

// Build a canonical Blender Z-up c2w pose from azimuth/elevation degrees (0 front at (0,-d,0),
// 90 viewer right at (+d,0,0), 180 back at (0,+d,0), 270 left at (-d,0,0), el +90 top).
ViewCamera pixal3d_view_from_azel(float az_deg, float el_deg, float camera_angle_x, float distance);

// Compute per-view world-to-camera matrices matching Pixal3D compute_relative_calc_mat:
//   calc_mat_i = F * inv(C_0) * C_i,   out_w2c[i] = inv(calc_mat_i)
// where view 0 snaps identically to canonical front F with distance ||C_0[:3,3]||.
void pixal3d_relative_w2c(const std::vector<ViewCamera>& views,
                          std::vector<std::array<float, 16>>& out_w2c);

// Project the centre of one grid cell of an R^3 grid to (x, y) pixel coordinates in an
// `image_resolution`-sized frame. Cells are indexed as the DiT tokenizes a dense grid: value
// along each axis is linspace(-1, 1, R)[i].
void pixal3d_project_cell(int R, int cx, int cy, int cz, const CameraParams& cam,
                          int image_resolution, float& px, float& py);

// Matrix form of pixal3d_project_cell using an explicit row-major 4x4 world-to-camera matrix.
void pixal3d_project_cell_mat(int R, int cx, int cy, int cz, const float w2c[16],
                              float camera_angle_x, float mesh_scale,
                              int image_resolution, float& px, float& py);

// Load a Pixal3D multi-view transforms.json bundle (dependency-free parser).
bool pixal3d_load_views_json(const std::string& json_path, ViewsJsonBundle& out, std::string& error);

// The negative branch of classifier-free guidance is zeros_like(proj) — up to 400 MB at the
// texture stage's token budget — so it is not materialized: pass a null proj pointer and the
// runner zeroes the input tensor on the device instead.
struct ProjCond {
    std::vector<float> global;      // [1024 * 5] cls + 4 register tokens, channel-major
    std::vector<float> proj;        // [proj_ch * N] channel-major, one column per DiT token
    int proj_ch = 1024;
    int n_global = 5;
};

// Build the projection conditioning for one stage.
//   dino      : full dinov3_encode output, [1024, 5 + (S/16)^2] channel-major.
//   S         : the image size that produced `dino` (512 or 1024).
//   grid_res  : the projection grid resolution for this stage.
//   proj_ch   : the stage's proj_in_channels, read off its own proj_linear weight — 1024 for the
//               bare feature map, 2048 when the stage concatenates a NAF-upsampled copy.
//   coords    : nullptr for the dense sparse-structure stage (tokens = all grid_res^3 cells in
//               DiT order), otherwise the active voxel list, one token per entry.
//   naf       : NAF model, or nullptr. With proj_ch 2048 and no NAF model the upsampled half is
//               filled with the low-resolution samples so the stage still runs (--no-naf); that
//               is a degraded input, not an equivalent one.
//   img01     : raw [0,1] guide image, [3,S,S] torch CHW — required when `naf` is given.
//   naf_out   : NAF target resolution for this stage.
// Sample the same 3-D points from two DINOv3 feature maps produced at different input sizes and
// report the mean cosine similarity. Both maps encode the same image, so a point's features must
// agree strongly across them; the value only collapses if one map is being read with the wrong
// spatial layout. This isolates "the conditioning is wrong at 1024 but right at 512", which no
// other statistic in the pipeline can distinguish from a bad latent.
double pixal3d_cross_res_agreement(const std::vector<float>& dino_a, int Sa,
                                   const std::vector<float>& dino_b, int Sb,
                                   int grid_res, const CameraParams& cam,
                                   const std::vector<std::array<int, 3>>& coords);

ProjCond pixal3d_proj_cond(const std::vector<float>& dino, int S, int grid_res, int proj_ch,
                           const CameraParams& cam,
                           const std::vector<std::array<int, 3>>* coords,
                           const Model* naf, const std::vector<float>* img01, int naf_out);

// Multi-view projection conditioning matching DinoV3ProjMultiViewFeatureExtractor(fusion="average"):
// accumulates each view's projected LR (+ optional NAF HR) features in-place and averages over V,
// and averages the 5 global tokens (cls + 4 registers) over V.
ProjCond pixal3d_proj_cond_mv(const std::vector<const std::vector<float>*>& dinos,
                              int S, int grid_res, int proj_ch,
                              const std::vector<ViewCamera>& views, float mesh_scale,
                              const std::vector<std::array<int, 3>>* coords,
                              const Model* naf,
                              const std::vector<const std::vector<float>*>* img01s,
                              int naf_out);

} // namespace trellis
