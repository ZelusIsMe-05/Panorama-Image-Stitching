// ============================================================================
// stage6_warp_blend.h - Stage 6: cylindrical inverse warping + bilinear
//                       interpolation + distance-weighted feathering + crop
//
// Author  : Nguyen Dang Pha (23120315)
// Update  : header layout refactor with Codex assistance; shared math in stitch_helpers.h.
// Sources : M. Brown, D. G. Lowe, IJCV 2007 (cylindrical projection, see
//           below). Implemented from scratch (no external code).
//
// Why a cylinder: H maps B onto the image PLANE of A. When the camera rotates
// by a large angle, the part of B far from A's center is stretched without
// bound on that plane. The panorama is therefore drawn on a cylinder around
// A's camera, where every viewing direction gets the same pixel density.
// The cylinder axis is the rotation axis of the camera between the two shots
// (not A's own "up" direction): if the phone was slightly tilted while
// panning, both images still lie side by side at the same height on the
// cylinder, so the crop keeps more of their height ("wave correction",
// M. Brown and D. Lowe, "Automatic Panoramic Image Stitching using Invariant
// Features", IJCV 2007, Sec. 5).
//
// Data flow:
//   focal length f from H (the f for which R = K^-1 H K is closest to a rotation)
//   -> cylinder axis = rotation axis of R
//   -> project the borders of A and B onto the cylinder -> canvas bounding box
//   -> coverage mask (pixels seen by A or B) -> largest fully covered rectangle
//   -> for every pixel of that rectangle (independent "gather"): cylinder
//      direction -> point on A's plane -> sample A, and B at H^-1 of that point,
//      bilinear; blend by the distance of each sample to its own image border.
// warp_blend_pixel() does all of it for one output pixel, i.e. one fused kernel
// with one thread per output pixel and no write conflicts.
// ============================================================================
#ifndef STAGE6_WARP_BLEND_H
#define STAGE6_WARP_BLEND_H

#include "common.h"
#include "stitch_helpers.h"

#include <cmath>
#include <cstdint>


// ----------------------------------------------------------------------------
// Sequential implementations (V0)
// ----------------------------------------------------------------------------

/** Inverse of a 3x3 matrix in double precision; false if singular. */
bool invert_homography(const Homography& h, Homography& inv);

/**
 * Focal length (pixels) of the camera, from H alone: with image centers as
 * principal points, a pure rotation gives H ~ K R K^-1 with K = diag(f, f, 1).
 * Returns the f in [0.25, 4] x max(width) for which K^-1 H K (scaled to det 1)
 * is closest to a rotation, i.e. minimizes || M M^T - I ||_F.
 */
float estimate_focal(const Image& a, const Image& b, const Homography& h);

/**
 * Cylinder frame (rows e_x, e_y, e_z, in A's camera frame): e_y is the rotation
 * axis of R = K^-1 H K, i.e. (R32 - R23, R13 - R31, R21 - R12), oriented like A's
 * image y axis; e_z is A's optical axis made orthogonal to e_y; e_x = e_y x e_z.
 * Falls back to A's own axes when the rotation is too small to define an axis
 * or the axis is more than 60 degrees from vertical (not a horizontal pan).
 */
void cylinder_basis(const Image& a, const Image& b, const Homography& h, float focal, float* basis);

/**
 * Cylinder bounding box of A and of the projected borders of B (h maps B -> A).
 * view (with focal and basis already set) gets A's center and the cylinder
 * coordinates of canvas pixel (0, 0). Returns false if the canvas is
 * unreasonably large (a broken homography), so that Stage 6 never allocates a
 * huge image.
 */
bool compute_canvas(const Image& a, const Image& b, const Homography& h,
                    CylinderView& view, int& width, int& height);

/**
 * Largest axis-aligned rectangle of covered pixels in a width x height mask
 * (row-major, 1 = covered), via the "largest rectangle in a histogram" stack
 * algorithm on every row, O(width * height). Returns false if nothing is covered.
 */
bool largest_covered_rect(const uint8_t* mask, int width, int height,
                          int& x0, int& y0, int& rect_width, int& rect_height);

/**
 * Stage 6 entry point: warps A and B onto the cylinder, blends them and, if
 * crop is true, crops the panorama to the largest rectangle with no empty
 * (black) pixel; otherwise the whole canvas is kept with black where no image
 * covers it. Returns false if the canvas cannot be built from h.
 */
bool warp_and_blend(const Image& a, const Image& b, const Homography& h, Image& panorama,
                    bool crop = true);

#endif // STAGE6_WARP_BLEND_H
