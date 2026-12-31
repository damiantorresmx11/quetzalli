"""Quetzalli: a GPU path tracer written in Python with NVIDIA Warp."""
import warp as _wp

_wp.config.quiet = True
_wp.set_module_options({"enable_backward": False})

from .scene import Scene, Mesh, Material, srgb          # noqa: E402
from .render import Renderer                            # noqa: E402
from .temporal import Temporal                          # noqa: E402
from .film import Image                                 # noqa: E402
from . import denoise, geometry, sky                    # noqa: E402

__version__ = "0.1.0"
__all__ = ["Scene", "Mesh", "Material", "Renderer", "Image", "Temporal", "denoise", "geometry", "sky", "srgb"]
