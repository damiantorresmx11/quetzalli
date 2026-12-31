"""quetzalli model.glb -o picture.png: render a glTF file from the command line."""
import argparse
import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(prog="quetzalli", description="Path trace a .glb or .obj model.")
    p.add_argument("model")
    p.add_argument("-o", "--out", default="render.png", help=".png, .jpg or .exr")
    p.add_argument("--size", default="1280x960")
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--noise", type=float, default=.02, help="adaptive sampling threshold, 0 disables it")
    p.add_argument("--light", choices=("studio", "sky"), default="studio")
    p.add_argument("--azimuth", type=float, default=30.)
    p.add_argument("--elevation", type=float, default=15.)
    p.add_argument("--fov", type=float, default=30.)
    p.add_argument("--exposure", type=float, default=0.)
    p.add_argument("--look", choices=("agx", "aces", "linear"), default="agx")
    p.add_argument("--raw", action="store_true", help="skip the denoiser")
    p.add_argument("--device", default=None, help="cuda:0, cpu, ...")
    a = p.parse_args(argv)
    from . import Scene, geometry as G
    s = Scene(a.device)
    if a.model.lower().endswith(".obj"):
        s.add(s.mesh(*G.load_obj(a.model)), s.material(base=.7, rough=.5))
    else:
        G.GLTF(a.model).add_to(s)
    P = np.concatenate([o["mesh"].V @ M[:, :3].T + M[:, 3] for o in s.objs for M in o["M"]])
    lo, hi = P.min(0), P.max(0)
    c, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    s.add(s.mesh(*G.plane((60 * r, 60 * r), center=(c[0], lo[1], c[2]))), s.material(base=.35, rough=.6))
    az, el = np.radians(a.azimuth), np.radians(a.elevation)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    w, h = map(int, a.size.split("x"))
    k = r / np.sin(np.radians(a.fov) / 2) / min(1, w / h)
    s.camera(c + d * k, c, fov=a.fov)
    if a.light == "sky":
        s.sun_sky(40, a.azimuth + 130, 1.5)
    else:
        s.environment(.25)
        s.rect_light(c + np.array([1.8, 2.4, 2.2]) * r, c, (1.5 * r, 1.5 * r), 14)
        s.rect_light(c + np.array([-2.6, 1.6, -1.8]) * r, c, (1.2 * r, 2.4 * r), 10)
    im = s.render(w, h, a.spp, noise=a.noise, verbose=True)
    if not a.raw:
        im = im.denoise()
    if a.out.lower().endswith(".exr"):
        im.save(a.out)
    else:
        im.save(a.out, exposure=a.exposure - (2 if a.light == "sky" else 0), look=a.look)
    print(a.out)


if __name__ == "__main__":
    main()
