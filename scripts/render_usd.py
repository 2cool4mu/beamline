"""Render beamline USD scenes with Blender, headless.

Run with Blender's bundled Python, not the project venv (Blender is not a test
dependency, which is why this lives outside the test suite)::

    blender -b -P scripts/render_usd.py -- test_artifacts/jax/benchmarks/*.usdz

Each ``scene.usdz`` is rendered to ``scene.png`` alongside it (or to ``-o`` for
a single input). The scene is lit as a dark studio with the camera at a
three-quarter view, and the quadrant of every volume facing the camera is cut
away so the trajectories inside solenoids and cavities stay visible.

The framing covers the trajectories plus every volume overlapping them along the
beam axis, so e.g. the fringe coils of a cooling cell are only partly in frame.

With ``--movie`` the output is instead an H.264 ``scene.mp4`` in which the
particles fly through the beamline, each a glowing head trailed by its track.
All tracks advance together in their save-point index, which for the benchmarks
(saved on a common z grid) is a flat front sweeping along the beam. The camera
starts close on the entering bunch, follows its head along the cut-away side and
pulls back to the still's wide shot for the closing hold (``--static-camera``
keeps the wide shot throughout). Track and head widths have a minimum in screen
pixels, recomputed per frame from the camera distance, and the exporter's label
textures are replaced by their flat background color (``--labels`` keeps them),
since the camera sees them mirrored from inside.

Options (after ``--``): ``--samples``, ``--resolution WxH``, ``--no-cutaway``,
``--opacity`` (of the volumes, so tracks show through the uncut quadrants),
``--min-track-px`` (thicken trajectories thinner than this many pixels, so a
sub-millimeter beam is still visible), ``--cpu``, and for movies ``--frames``
(of particle motion), ``--hold`` (frames held at the end), ``--fps``.

``--blend scene.blend`` saves the fully set-up scene instead of rendering, to
adjust interactively (e.g. tune the camera move). The output path (relative to
the .blend) and render settings are saved with it. Render it afterwards with::

    blender -b -P scripts/render_usd.py -- scene.blend

which renders the movie or still the file is set up for, on the GPU unless
``--cpu`` (plain ``blender -b scene.blend -a`` works too, but uses the CPU,
since GPU selection is a user preference that the .blend does not carry).
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

TRACK_COLOR = (1.0, 0.55, 0.12)  # warm orange glow
HEAD_COLOR = (1.0, 0.8, 0.45)  # hotter than the trail it leaves
BACKGROUND = (0.012, 0.014, 0.02)
GROUND = (0.03, 0.032, 0.038)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="render_usd.py", description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help=".usd/.usdz scenes, or a saved .blend"
    )
    parser.add_argument("-o", "--output", type=Path, help="output image (one input)")
    parser.add_argument(
        "--samples", type=int, help="default 128 for stills, 64 for movies"
    )
    parser.add_argument("--resolution", default="1920x1080")
    parser.add_argument("--no-cutaway", dest="cutaway", action="store_false")
    parser.add_argument("--opacity", type=float, default=0.5, help="of the volumes")
    parser.add_argument("--min-track-px", type=float, default=1.5)
    parser.add_argument("--movie", action="store_true", help="render an .mp4")
    parser.add_argument("--frames", type=int, default=120, help="of particle motion")
    parser.add_argument("--hold", type=int, default=36, help="frames held at the end")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--static-camera", action="store_true", help="movie: keep the wide shot"
    )
    parser.add_argument(
        "--labels", action="store_true", help="movie: keep the label textures"
    )
    parser.add_argument(
        "--blend",
        type=Path,
        help="save the set-up scene here instead of rendering (one input)",
    )
    parser.add_argument("--cpu", action="store_true", help="do not try the GPU")
    args = parser.parse_args(argv)
    if (args.output or args.blend) and len(args.inputs) > 1:
        parser.error("--output and --blend need exactly one input")
    return args


def world_bbox(objs) -> tuple[Vector, Vector]:
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for obj in objs:
        for corner in obj.bound_box:
            p = obj.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    return lo, hi


def axial_range(objs, axis: Vector) -> tuple[float, float]:
    vals = [
        (obj.matrix_world @ Vector(c)).dot(axis) for obj in objs for c in obj.bound_box
    ]
    return min(vals), max(vals)


def emission_material(name: str, color, strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nodes = mat.node_tree.nodes
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def style_volume_materials(volumes, opacity: float) -> None:
    """Keep the exporter's per-type textures, with a glossy finish"""
    for mat in {slot.material for obj in volumes for slot in obj.material_slots}:
        if mat is None or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Alpha"].default_value = opacity
                node.inputs["Roughness"].default_value = 0.35
                node.inputs["Metallic"].default_value = 0.3
                node.inputs["Coat Weight"].default_value = 0.3


def flatten_label_textures(volumes) -> None:
    """Replace each volume's label texture by its dominant (background) color"""
    from collections import Counter

    def srgb_to_linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    for mat in {slot.material for obj in volumes for slot in obj.material_slots}:
        if mat is None or mat.node_tree is None:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        tex = next((n for n in nodes if n.type == "TEX_IMAGE" and n.image), None)
        if bsdf is None or tex is None:
            continue
        px = tex.image.pixels[:]
        counts = Counter(
            tuple(round(px[i + k], 2) for k in range(3)) for i in range(0, len(px), 28)
        )
        rgb = counts.most_common(1)[0][0]
        if tex.image.colorspace_settings.name.lower().startswith("srgb"):
            rgb = tuple(srgb_to_linear(c) for c in rgb)
        base = bsdf.inputs["Base Color"]
        for link in list(base.links):
            links.remove(link)
        base.default_value = (*rgb, 1.0)


def add_cutaway(volumes, center: Vector, beam: Vector, side: Vector, up: Vector):
    """Boolean away the quadrant facing the camera (+side, +up of the axis)"""
    size = max(max(o.dimensions) for o in volumes) * 10.0
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    cutter = bpy.context.active_object
    cutter.name = "cutaway"
    rot = Matrix((side, beam, up)).transposed().to_4x4()
    # Unit cube spans [-0.5, 0.5]; shift so it covers side > 0 and up > 0 only
    offset = (side + up) * (size / 2)
    cutter.matrix_world = (
        Matrix.Translation(center + offset) @ rot @ Matrix.Diagonal((size,) * 3 + (1,))
    )
    cutter.hide_render = True
    cutter.display_type = "WIRE"
    for obj in volumes:
        mod = obj.modifiers.new("cutaway", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.object = cutter


def _socket(node, name: str, kind: str = "inputs"):
    """The enabled socket called ``name`` (some nodes have several per mode)"""
    return next(s for s in getattr(node, kind) if s.name == name and s.enabled)


def beam_motion_nodes(
    track_mat,
    head_mat,
    head_radius: float,
    frame_start: int,
    frame_end: int,
    camera,
    per_px: float,
    min_track_px: float,
    min_head_px: float,
) -> bpy.types.NodeTree:
    """Geometry nodes: trim each curve to the current frame and cap it with a head

    The trim factor runs 0 -> 1 linearly over ``frame_start..frame_end``
    (clamped, so the full tracks hold afterwards). ``head_radius`` is in the
    curve object's local units. Trails are at least ``min_track_px`` and heads
    ``min_head_px`` pixels wide, from each point's distance to ``camera`` times
    ``per_px``, the size of a pixel per unit distance.
    """
    ng = bpy.data.node_groups.new("beam_motion", "GeometryNodeTree")
    ng.interface.new_socket(
        "Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    ng.interface.new_socket(
        "Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    nodes, links = ng.nodes, ng.links

    def node(kind, **props):
        n = nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    group_in = node("NodeGroupInput")
    group_out = node("NodeGroupOutput")
    time = node("GeometryNodeInputSceneTime")
    progress = node("ShaderNodeMapRange", clamp=True)
    _socket(progress, "From Min").default_value = frame_start
    _socket(progress, "From Max").default_value = frame_end
    links.new(_socket(time, "Frame", "outputs"), _socket(progress, "Value"))

    trim = node("GeometryNodeTrimCurve", mode="FACTOR")
    _socket(trim, "Start").default_value = 0.0
    links.new(group_in.outputs[0], _socket(trim, "Curve"))
    links.new(_socket(progress, "Result", "outputs"), _socket(trim, "End"))

    # Distance to the camera, in the curve object's local units
    cam_info = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    _socket(cam_info, "Object").default_value = camera
    dist = node("ShaderNodeVectorMath", operation="DISTANCE")
    links.new(node("GeometryNodeInputPosition").outputs[0], dist.inputs[0])
    links.new(_socket(cam_info, "Location", "outputs"), dist.inputs[1])

    def at_least_px(radius, px: float):
        """max(radius, the radius of a px-wide line at this point's distance)"""
        floor = node("ShaderNodeMath", operation="MULTIPLY")
        links.new(_socket(dist, "Value", "outputs"), floor.inputs[0])
        floor.inputs[1].default_value = px / 2 * per_px
        out = node("ShaderNodeMath", operation="MAXIMUM")
        if isinstance(radius, float):
            out.inputs[0].default_value = radius
        else:
            links.new(radius, out.inputs[0])
        links.new(floor.outputs[0], out.inputs[1])
        return out.outputs[0]

    set_radius = node("GeometryNodeSetCurveRadius")
    links.new(_socket(trim, "Curve", "outputs"), _socket(set_radius, "Curve"))
    links.new(
        at_least_px(node("GeometryNodeInputRadius").outputs[0], min_track_px),
        _socket(set_radius, "Radius"),
    )
    trail = node("GeometryNodeSetMaterial")
    _socket(trail, "Material").default_value = track_mat
    links.new(_socket(set_radius, "Curve", "outputs"), _socket(trail, "Geometry"))

    # A sphere at the last remaining point of every trimmed curve
    tip = node("GeometryNodeCurveEndpointSelection")
    _socket(tip, "Start Size").default_value = 0
    _socket(tip, "End Size").default_value = 1
    sphere = node("GeometryNodeMeshUVSphere")
    _socket(sphere, "Radius").default_value = 1.0
    _socket(sphere, "Segments").default_value = 16
    _socket(sphere, "Rings").default_value = 8
    heads = node("GeometryNodeInstanceOnPoints")
    links.new(_socket(trim, "Curve", "outputs"), _socket(heads, "Points"))
    links.new(_socket(tip, "Selection", "outputs"), _socket(heads, "Selection"))
    links.new(_socket(sphere, "Mesh", "outputs"), _socket(heads, "Instance"))
    links.new(at_least_px(head_radius, min_head_px), _socket(heads, "Scale"))
    realize = node("GeometryNodeRealizeInstances")
    links.new(_socket(heads, "Instances", "outputs"), _socket(realize, "Geometry"))
    head_set = node("GeometryNodeSetMaterial")
    _socket(head_set, "Material").default_value = head_mat
    links.new(_socket(realize, "Geometry", "outputs"), _socket(head_set, "Geometry"))

    join = node("GeometryNodeJoinGeometry")
    links.new(_socket(trail, "Geometry", "outputs"), _socket(join, "Geometry"))
    links.new(_socket(head_set, "Geometry", "outputs"), _socket(join, "Geometry"))
    links.new(_socket(join, "Geometry", "outputs"), group_out.inputs[0])
    return ng


def setup_world() -> None:
    world = bpy.data.worlds.new("studio")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*BACKGROUND, 1.0)
    bg.inputs["Strength"].default_value = 1.0


def add_area_light(name, location: Vector, target: Vector, energy, size, color):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (target - location).to_track_quat("-Z", "Y").to_euler()
    return obj


def fit_camera(cam_obj, corners, center: Vector, direction: Vector, aspect: float):
    """Place the camera along ``direction`` from ``center`` so every corner fits"""
    cam = cam_obj.data
    rot = (-direction).to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot.to_euler()
    right = rot @ Vector((1, 0, 0))
    upv = rot @ Vector((0, 1, 0))
    fwd = rot @ Vector((0, 0, -1))
    # sensor_fit AUTO: the field of view applies to the longer image side
    fov = cam.angle
    tan_h = math.tan(fov / 2) if aspect >= 1 else math.tan(fov / 2) * aspect
    tan_v = tan_h / aspect
    dist = 0.0
    for p in corners:
        rel = p - center
        x, y, z = rel.dot(right), rel.dot(upv), rel.dot(fwd)
        dist = max(dist, abs(x) / tan_h - z, abs(y) / tan_v - z)
    dist *= 1.08  # margin
    cam_obj.location = center + direction * dist
    cam.clip_start = dist / 1000
    cam.clip_end = dist * 100
    return dist


# Follow move, tuned on benchmark 4 (absorber), as fractions of the scene scale
# S: (motion fraction, camera (side, behind the bunch front, up), target ahead
# of the front). Followed by a pull-back to the wide shot.
CAMERA_KEYS = [
    (0.0, (0.79, 0.72, 0.29), 0.025),
    (0.16, (0.72, 0.56, 0.26), 0.075),
    (0.41, (0.79, 0.51, 0.29), 0.075),
    (0.66, (0.86, 0.49, 0.32), 0.075),
    (0.92, (1.08, 0.50, 0.43), -0.025),
]


def add_camera_move(
    cam_obj, args, t0, t1, scale, beam: Vector, side: Vector, up: Vector
) -> None:
    """Keyframe the follow move, ending on the camera's current (wide) shot

    The camera aims at an empty, ``cam_target``, so the move can be adjusted by
    dragging just two objects. Positions are relative to the bunch front, which
    sweeps from ``t0`` to ``t1`` along ``beam`` over the motion frames.
    """
    scene = bpy.context.scene
    bpy.context.view_layer.update()  # for cam_obj.matrix_world
    wide_loc = cam_obj.location.copy()
    fwd = cam_obj.matrix_world.to_3x3() @ Vector((0, 0, -1))
    # The wide shot looks at the beam axis: aim there along the current view
    perp = fwd - fwd.dot(beam) * beam
    t = -wide_loc.dot(perp) / fwd.dot(perp)
    wide_target = (wide_loc + t * fwd).dot(beam) * beam

    target = bpy.data.objects.new("cam_target", None)
    target.empty_display_size = 0.05 * scale
    scene.collection.objects.link(target)
    track = cam_obj.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    def key(frame, cam_loc, target_loc):
        cam_obj.location = cam_loc
        cam_obj.keyframe_insert("location", frame=frame)
        target.location = target_loc
        target.keyframe_insert("location", frame=frame)

    for fraction, (s, behind, u), ahead in CAMERA_KEYS:
        front = t0 + (t1 - t0) * fraction
        frame = round(1 + (args.frames - 1) * fraction)
        key(
            frame,
            beam * (front - behind * scale) + side * s * scale + up * u * scale,
            beam * (front + ahead * scale),
        )
    key(scene.frame_end - max(args.hold // 6, 0), wide_loc, wide_target)


def setup_movie(args) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = args.frames + args.hold
    scene.render.fps = args.fps
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):  # Blender >= 4.5
        settings.media_type = "VIDEO"
    settings.file_format = "FFMPEG"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    ffmpeg.constant_rate_factor = "HIGH"
    # H.264 needs even frame dimensions
    scene.render.resolution_x -= scene.render.resolution_x % 2
    scene.render.resolution_y -= scene.render.resolution_y % 2
    # Only the tracks change between frames: keep the rest (BVH, booleans) loaded
    scene.render.use_persistent_data = True


def setup_render(args, out: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    w, h = (int(v) for v in args.resolution.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(out.resolve())
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    cycles = scene.cycles
    # The denoiser hides the difference in motion, at half the render time
    cycles.samples = args.samples or (64 if args.movie else 128)
    cycles.use_denoising = True
    enable_gpu(args)


def enable_gpu(args) -> None:
    """Render on the first GPU backend with a device, unless --cpu"""
    if args.cpu:
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type != "CPU" for d in prefs.devices):
            # GPU only: sharing tiles with the CPU is slower on Apple Silicon
            for d in prefs.devices:
                d.use = d.type != "CPU"
            bpy.context.scene.cycles.device = "GPU"
            return


def render_blend(path: Path, args) -> None:
    """Render a saved scene as it is set up: a movie if its format is video"""
    bpy.ops.wm.open_mainfile(filepath=str(path))
    enable_gpu(args)
    scene = bpy.context.scene
    if scene.render.image_settings.file_format == "FFMPEG":
        bpy.ops.render.render(animation=True)
    else:
        bpy.ops.render.render(write_still=True)
    print(f"render_usd: wrote {bpy.path.abspath(scene.render.filepath)}")  # noqa: T201


def render(path: Path, out: Path, args) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(path))

    objs = list(bpy.data.objects)
    tracks = [o for o in objs if o.type == "CURVES"]
    # Moving markers are for interactive viewers; a still shows the full trail
    markers = [o for o in objs if o.name.endswith("_marker")]
    for obj in markers:
        for child in obj.children_recursive:
            bpy.data.objects.remove(child)
        bpy.data.objects.remove(obj)
    volumes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not tracks and not volumes:
        raise RuntimeError(f"{path}: nothing to render")

    # The exporter authors the beam along USD z; find where the importer put it
    beam = (
        (volumes or tracks)[0].matrix_world.to_3x3() @ Vector((0, 0, 1))
    ).normalized()
    up = Vector((0, 0, 1)) if abs(beam.z) < 0.9 else Vector((0, 1, 0))
    side = beam.cross(up).normalized()
    up = side.cross(beam).normalized()

    # Frame the tracks and whatever overlaps them along the beam
    if tracks:
        t0, t1 = axial_range(tracks, beam)
        framed = tracks + [
            v for v in volumes if (r := axial_range([v], beam))[1] > t0 and r[0] < t1
        ]
    else:
        framed = volumes
    lo, hi = world_bbox(framed)
    center = (lo + hi) / 2
    # The beam axis is the USD z axis, through the origin: center on it
    # transversely so the cutaway corner runs along the beam
    center = center.dot(beam) * beam

    style_volume_materials(volumes, args.opacity)
    if args.movie and not args.labels:
        flatten_label_textures(volumes)
    if args.cutaway and volumes:
        add_cutaway(volumes, center, beam, side, up)

    track_mat = emission_material("track", TRACK_COLOR, 2.0)
    for obj in tracks:
        obj.data.materials.clear()
        obj.data.materials.append(track_mat)

    # Camera: three-quarter view from the cut-away side, slightly upstream
    direction = (side * 1.0 + up * 0.55 - beam * 0.45).normalized()
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = 50
    cam_obj = bpy.data.objects.new("camera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    w, h = (int(v) for v in args.resolution.lower().split("x"))
    corners = [
        Vector((x, y, z))
        for x in (lo.x, hi.x)
        for y in (lo.y, hi.y)
        for z in (lo.z, hi.z)
    ]
    dist = fit_camera(cam_obj, corners, center, direction, w / h)

    # Size of a pixel per unit distance from the camera
    per_px = 2 * math.tan(cam_data.angle / 2) / max(w, h)
    px = dist * per_px
    # Keep tracks at least min_track_px wide at the framed distance (movies do
    # this per frame instead, as the camera moves)
    for obj in tracks if not args.movie else []:
        scale = obj.matrix_world.to_scale().x
        radius = obj.data.attributes.get("radius")
        if radius is None:
            continue
        floor = args.min_track_px * px / 2 / scale
        for item in radius.data:
            item.value = max(item.value, floor)

    if args.movie and tracks:
        # Heads four times the trail width, and at least 6 px across
        radius = tracks[0].data.attributes.get("radius")
        trail_r = (
            max((item.value for item in radius.data), default=0.0) if radius else 0
        )
        head_mat = emission_material("head", HEAD_COLOR, 12.0)
        ng = beam_motion_nodes(
            track_mat,
            head_mat,
            4 * trail_r,
            1,
            args.frames,
            cam_obj,
            per_px,
            args.min_track_px,
            6.0,
        )
        for obj in tracks:
            obj.data.materials.append(head_mat)
            obj.modifiers.new("beam_motion", "NODES").node_group = ng

    # Lights scale with the scene
    extent = (hi - lo).length
    target = center
    add_area_light(
        "key",
        center + (side * 0.6 + up * 1.0 - beam * 0.6).normalized() * extent * 1.5,
        target,
        energy=30 * extent**2,
        size=extent * 0.8,
        color=(1.0, 0.96, 0.9),
    )
    add_area_light(
        "fill",
        center + (side * 1.0 + up * 0.2 + beam * 0.8).normalized() * extent * 1.5,
        target,
        energy=8 * extent**2,
        size=extent,
        color=(0.8, 0.88, 1.0),
    )
    add_area_light(
        "rim",
        center + (-side * 1.0 + up * 0.8).normalized() * extent * 1.5,
        target,
        energy=25 * extent**2,
        size=extent * 0.5,
        color=(0.7, 0.8, 1.0),
    )

    # Dark ground plane to catch shadows and ground the parts
    all_lo, _ = world_bbox(volumes or tracks)
    bpy.ops.mesh.primitive_plane_add(size=extent * 40)
    ground = bpy.context.active_object
    ground.location = center + up * ((all_lo - center).dot(up) - 0.02 * extent)
    ground.rotation_euler = up.to_track_quat("Z", "Y").to_euler()
    gmat = bpy.data.materials.new("ground")
    gbsdf = gmat.node_tree.nodes["Principled BSDF"]
    gbsdf.inputs["Base Color"].default_value = (*GROUND, 1.0)
    gbsdf.inputs["Roughness"].default_value = 0.5
    ground.data.materials.append(gmat)

    setup_world()
    setup_render(args, out)
    if args.movie:
        setup_movie(args)
        if tracks and not args.static_camera:
            # Scene scale: the tracked length, or half the framed width if the
            # tracks are short (e.g. a thin absorber)
            width = max((hi - lo).dot(side), (hi - lo).dot(up))
            add_camera_move(
                cam_obj, args, t0, t1, max(t1 - t0, width / 2), beam, side, up
            )
    if args.blend:
        # Textures were extracted from the usdz to a temporary directory
        bpy.ops.file.pack_all()
        blend = args.blend.resolve()
        bpy.context.scene.render.filepath = bpy.path.relpath(
            str(out.resolve()), start=str(blend.parent)
        )
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        print(f"render_usd: saved {args.blend}, rendering to {out}")  # noqa: T201
        return
    if args.movie:
        bpy.ops.render.render(animation=True)
    else:
        bpy.ops.render.render(write_still=True)
    print(f"render_usd: wrote {out}")  # noqa: T201


def main() -> None:
    args = parse_args()
    for path in args.inputs:
        if path.suffix == ".blend":
            render_blend(path, args)
            continue
        out = args.output or path.with_suffix(".mp4" if args.movie else ".png")
        render(path, out, args)


if __name__ == "__main__":
    main()
