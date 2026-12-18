# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrated rays and anchor-based rigid/similarity transforms.

Image coordinates use COLMAP half-integer centres on the encoded raster. EXIF
display rotation is never applied implicitly. Triangulation covariances below
are conditional on the supplied cameras, not full block-adjustment uncertainty.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from dronestrata.georeference import Similarity3D, _weighted_umeyama


def _quadratic_min(a, b, limit):
    values = [1., 1.+a*limit+b*limit*limit]
    if b > 0 and 0 < -a/(2*b) < limit:
        values.append(1.-a*a/(4*b))
    return min(values)


def _distort(xy, camera):
    x, y = xy.T
    r2 = x*x+y*y
    k1, k2, p1, p2 = (camera[k] for k in ('k1', 'k2', 'p1', 'p2'))
    f = 1+k1*r2+k2*r2*r2
    a = 2*k1+4*k2*r2
    out = np.column_stack((x*f+2*p1*x*y+p2*(r2+2*x*x),
                           y*f+p1*(r2+2*y*y)+2*p2*x*y))
    jac = np.empty((len(x), 2, 2))
    jac[:, 0, 0] = f+a*x*x+2*p1*y+6*p2*x
    jac[:, 0, 1] = jac[:, 1, 0] = a*x*y+2*p1*x+2*p2*y
    jac[:, 1, 1] = f+a*y*y+6*p1*y+2*p2*x
    return out, jac


def source_pixel_support(camera, u, v):
    return (np.isfinite(u) & np.isfinite(v) & (u >= .5) & (u <= camera["w"] - .5)
            & (v >= .5) & (v <= camera["h"] - .5))


@dataclass(frozen=True)
class View:
    name: str
    camera: dict
    rotation: np.ndarray
    center: np.ndarray
    radius: float = 0.

    def __post_init__(self):
        camera = dict(self.camera)
        for key in ('k1', 'k2', 'p1', 'p2'):
            camera.setdefault(key, 0.)
        required = ('w', 'h', 'fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2')
        if not all(k in camera and not isinstance(camera[k],bool)
                   and isinstance(camera[k],(int,float)) and np.isfinite(camera[k]) for k in required):
            raise ValueError("incomplete or non-finite calibration")
        if (min(camera['w'], camera['h'], camera['fx'], camera['fy']) <= 0
                or any(int(camera[k]) != camera[k] for k in ('w', 'h'))):
            raise ValueError("invalid image dimensions or focal length")
        rotation, center = np.array(self.rotation, float), np.array(self.center, float)
        if (rotation.shape != (3, 3) or center.shape != (3,)
                or not np.isfinite(rotation).all() or not np.isfinite(center).all()
                or not np.allclose(rotation@rotation.T, np.eye(3), atol=1e-10, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-10, rtol=0)):
            raise ValueError("requires a proper world-to-camera rotation and finite centre")
        corners = np.array([[u, v] for u in (.5, camera['w']-.5) for v in (.5, camera['h']-.5)])
        normalized = (corners-[camera['cx'], camera['cy']])/[camera['fx'], camera['fy']]
        radius = self.radius or 2*float(np.linalg.norm(normalized, axis=1).max())+.01
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("invalid normalized lens domain")
        # Sufficient injectivity certificate on a convex disk: positive definite
        # symmetric distortion Jacobian. Tangential operator norm <= 8*r*|p|.
        lower = min(_quadratic_min(camera['k1'], camera['k2'], radius**2),
                    _quadratic_min(3*camera['k1'], 5*camera['k2'], radius**2))
        lower -= 8*radius*np.hypot(camera['p1'], camera['p2'])
        if lower <= 1e-8:
            raise ValueError("lens inverse not qualified on declared domain")
        rotation.flags.writeable = center.flags.writeable = False
        object.__setattr__(self, 'camera', camera)
        object.__setattr__(self, 'rotation', rotation)
        object.__setattr__(self, 'center', center)
        object.__setattr__(self, 'radius', radius)

    @property
    def pose(self):
        return {'R': self.rotation, 't': -self.rotation@self.center, 'center': self.center}

    def project(self, points):
        points = np.asarray(points, float)
        q = (points - self.center) @ self.rotation.T
        with np.errstate(divide="ignore", invalid="ignore"):
            distorted, _ = _distort(q[:, :2] / q[:, 2:3], self.camera)
        u, v = (distorted * [self.camera["fx"], self.camera["fy"]]
                + [self.camera["cx"], self.camera["cy"]]).T
        return u, v, q[:, 2], (q[:, 2] > .1) & source_pixel_support(self.camera, u, v)

    def rays(self, pixels):
        pixels = np.asarray(pixels, float)
        if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
            raise ValueError("pixels must be finite (N, 2) coordinates")
        target = (pixels-[self.camera['cx'], self.camera['cy']])/[self.camera['fx'], self.camera['fy']]
        xy = target.copy()
        for _ in range(40):
            value, jac = _distort(xy, self.camera)
            error = value-target
            if np.max(np.abs(error), initial=0) < 1e-13:
                break
            try:
                delta = np.linalg.solve(jac, error[..., None])[..., 0]
            except np.linalg.LinAlgError as exc:
                raise ValueError("singular lens inverse") from exc
            xy -= delta
            if not np.isfinite(xy).all():
                raise ValueError("non-finite lens inverse")
        value, _ = _distort(xy, self.camera)
        if (np.any(np.linalg.norm(xy, axis=1) > self.radius)
                or np.max(np.abs(value-target), initial=0) > 1e-10):
            raise ValueError("lens inverse outside qualified domain or did not converge")
        direction = np.column_stack((xy, np.ones(len(xy))))@self.rotation
        return direction/np.linalg.norm(direction, axis=1)[:, None]

    def transformed(self, transform):
        validate_similarity(transform)
        return View(self.name, self.camera, self.rotation@np.asarray(transform.rotation).T,
                    transform.apply([self.center])[0], self.radius)


def validate_similarity(transform):
    r = np.asarray(transform.rotation, float)
    if (not np.isfinite(transform.scale) or transform.scale <= 0
            or r.shape != (3, 3) or not np.isfinite(transform.translation).all()
            or not np.allclose(r@r.T, np.eye(3), atol=1e-10, rtol=0)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-10, rtol=0)):
        raise ValueError("invalid proper 3D similarity")


def positive_covariance(value, size):
    covariance = np.asarray(value, float)
    if (covariance.shape != (size, size) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-14, rtol=1e-10)):
        raise ValueError("covariance must be finite and symmetric with declared dimensions")
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    return covariance


def triangulate(observations, views):
    """Weighted pixel fit of one declared anchor; duplicate views are rejected."""
    if len(observations) < 2 or len({o['image'] for o in observations}) != len(observations):
        raise ValueError("triangulation requires at least two distinct images")
    rays, centers = [], []
    for o in observations:
        view = views[o['image']]
        pixel = np.asarray(o['pixel'], float)
        if pixel.shape != (2,) or not source_pixel_support(view.camera, *pixel):
            raise ValueError("anchor observation is outside source support")
        if isinstance(o['sigma_px'], bool) or not np.isfinite(o['sigma_px']) or o['sigma_px'] <= 0:
            raise ValueError("anchor image uncertainty must be positive")
        rays.append(view.rays(pixel[None])[0])
        centers.append(view.center)
    rays, centers = np.asarray(rays), np.asarray(centers)
    projectors = np.eye(3)-rays[:, :, None]*rays[:, None, :]
    normal = projectors.sum(axis=0)
    if np.linalg.eigvalsh(normal)[0] < 1e-8:
        raise ValueError("anchor rays have insufficient triangulation geometry")
    point = np.linalg.solve(normal, np.einsum('nij,nj->i', projectors, centers))

    def linearize(p):
        residual, rows = [], []
        for o in observations:
            view = views[o['image']]
            q = view.rotation@(p-view.center)
            if q[2] <= .1:
                raise ValueError("triangulated anchor behind camera")
            xy = q[:2] / q[2]
            distorted, jac = _distort(xy[None], view.camera)
            focal = np.array([view.camera["fx"], view.camera["fy"]])
            uv = focal * distorted[0] + [view.camera["cx"], view.camera["cy"]]
            jq = (focal[:, None] * jac[0]) @ np.column_stack((np.eye(2), -xy)) / q[2]
            residual.extend((uv-np.asarray(o['pixel']))/o['sigma_px'])
            rows.extend(jq@view.rotation/o['sigma_px'])
        return np.asarray(residual), np.asarray(rows)

    for _ in range(30):
        residual, jac = linearize(point)
        step, _, rank, _ = np.linalg.lstsq(jac, -residual, rcond=1e-10)
        if rank != 3:
            raise ValueError("unobservable triangulated anchor")
        if np.linalg.norm(step) <= 1e-10*max(1., np.linalg.norm(point)):
            break
        for power in range(15):
            candidate = point+step*2.**-power
            new, _ = linearize(candidate)
            if new@new < residual@residual:
                point = candidate
                break
        else:
            raise ValueError("anchor triangulation failed to converge")
    else:
        raise ValueError("anchor triangulation iteration limit")
    residual, jac = linearize(point)
    return point, np.linalg.inv(jac.T@jac), {'weighted_residual_norm': float(np.linalg.norm(residual)),
        'observations': len(observations), 'covariance_scope': 'conditional_on_supplied_cameras'}


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _exp_rotation(v):
    angle = np.linalg.norm(v)
    matrix = _skew(v)
    if angle < 1e-8:
        return np.eye(3)+matrix+.5*matrix@matrix
    return np.eye(3)+np.sin(angle)/angle*matrix+(1-np.cos(angle))/angle**2*matrix@matrix


def fit_similarity(source, target, covariance, *, allow_scale=True):
    """One generalized least-squares 3D transform with a full target covariance.

    Shared reference errors can be supplied as off-diagonal blocks. No robust
    removal, local warping, or checkpoint-dependent tuning is performed. Source
    positions are conditioned on; callers must describe omitted camera errors.
    Rigid evaluation alignment sets scale exactly to one throughout the solve.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3
            or len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("requires at least three finite 3D pairs")
    for points in (source, target):
        singular = np.linalg.svd(points-points.mean(axis=0), compute_uv=False)
        if singular[1] <= max(1e-8, singular[0]*1e-8):
            raise ValueError("alignment references are collinear or coincident")
    covariance = positive_covariance(covariance, 3*len(source))
    whitening = np.linalg.solve(np.linalg.cholesky(covariance), np.eye(3*len(source)))
    # Centre the solve to avoid ill-conditioned geographic translation columns.
    origin, destination = source.mean(axis=0), target.mean(axis=0)
    a, b = source-origin, target-destination
    initial = _weighted_umeyama(a, b)
    r, s = np.asarray(initial.rotation), initial.scale if allow_scale else 1.
    t = np.zeros(3)

    def residual(rotation, scale, translation):
        return whitening@(scale*a@rotation.T+translation-b).ravel()

    for _ in range(60):
        transformed = s*a@r.T
        jac = np.vstack([np.column_stack((np.eye(3), -_skew(p), p[:, None]))
                         if allow_scale else np.column_stack((np.eye(3), -_skew(p)))
                         for p in transformed])
        jac = whitening@jac
        error = residual(r, s, t)
        step, _, rank, _ = np.linalg.lstsq(jac, -error, rcond=1e-12)
        if rank != (7 if allow_scale else 6):
            raise ValueError("unobservable alignment")
        if np.linalg.norm(step) < 1e-10:
            break
        for power in range(20):
            delta = step*2.**-power
            nr, ns, nt = _exp_rotation(delta[3:6])@r, s*np.exp(delta[6]) if allow_scale else 1., t+delta[:3]
            candidate = residual(nr, ns, nt)
            if candidate@candidate < error@error:
                r, s, t = nr, ns, nt
                break
        else:
            if np.linalg.norm(jac.T@error) <= 1e-7*max(1., np.linalg.norm(error)):
                break
            raise ValueError("alignment failed to converge")
    else:
        raise ValueError("alignment iteration limit")
    result = Similarity3D(float(s), tuple(map(tuple, r)), tuple(destination+t-s*r@origin))
    validate_similarity(result)
    return result, {'method': 'full-covariance GLS, conditional on source geometry',
                    'scale_fitted': bool(allow_scale), 'reference_count': len(source),
                    'residuals_m': (result.apply(source)-target).tolist(),
                    'weighted_residual_norm': float(np.linalg.norm(residual(r, s, t)))}
