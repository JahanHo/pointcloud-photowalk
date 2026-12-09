"""Point Cloud Photo Walk for Blender."""

import json
from math import radians
from pathlib import Path
import time

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from bpy_extras.io_utils import ExportHelper, ImportHelper
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from . import capture, scene as spatial, session


WALK = None
QUEUE = session.PhotoQueue()
KEYMAP = []
OVERVIEW = None
DRAW = None
SHADER = None
ACTIVE_OBJECTS = {}


def marker_selected(scene):
    if 0 <= scene.pw_marker_index < len(scene.pw_markers):
        return scene.pw_markers[scene.pw_marker_index]
    return None


def follow_selection(context, selected):
    screen = context.screen.as_pointer()
    pointer = selected.as_pointer() if selected else None
    if ACTIVE_OBJECTS.get(screen) == pointer:
        return
    ACTIVE_OBJECTS[screen] = pointer
    if selected is not None and selected.get("photowalk_marker"):
        for index, marker in enumerate(context.scene.pw_markers):
            if marker.wire == selected:
                context.scene.pw_marker_index = index
                break


def folder_for(marker):
    return Path(bpy.path.abspath(marker.folder))


def generation_config(scene):
    return Path(bpy.path.abspath(scene.pw_config)) if scene.pw_config else None


def queue_photo(scene, marker):
    config = generation_config(scene)
    if not config:
        return False
    folder = folder_for(marker)
    receipt = folder / "photo_run.json"
    if receipt.exists() and not (folder / "photo.png").exists():
        history = folder / "attempts"
        history.mkdir(exist_ok=True)
        attempt = history / str(time.time_ns())
        attempt.mkdir()
        for name in ("photo_run.json", "model.log", "worker.log"):
            previous = folder / name
            if previous.exists():
                previous.replace(attempt / name)
    marker.status = "Queued"
    QUEUE.schedule(folder, config)
    return True


def load_packed(file, name):
    image = bpy.data.images.load(str(file), check_existing=False)
    image.name = name
    image.pack()
    return image


def display_photo(marker, image):
    shot = json.loads(marker.shot)
    spatial.mount_image(marker.wire.users_scene[0], marker, image, shot)
    marker.plane.hide_viewport = False


def check_photo(marker, pending):
    if marker.photo is not None or not marker.folder:
        return
    folder = folder_for(marker)
    if folder in pending:
        queue_current = QUEUE.current
        marker.status = "Generating" if queue_current and queue_current[0] == folder else "Queued"
        return
    awaiting_result = marker.status in {"Queued", "Generating"}
    if not awaiting_result and not (folder / "photo.png").is_file():
        return
    receipt = folder / "photo_run.json"
    if receipt.is_file():
        result = json.loads(receipt.read_text(encoding="utf-8"))
        if result["status"] == "completed":
            marker.photo = load_packed(folder / "photo.png", marker.name + " - generated")
            marker.status = "Ready"
            if marker.show_frame:
                display_photo(marker, marker.photo)
            return
        if awaiting_result:
            marker.status = result.get("error", "Generation failed")
    elif awaiting_result:
        marker.status = "Generation was interrupted. Generate again to resume."


class PW_Marker(bpy.types.PropertyGroup):
    folder: StringProperty(subtype="DIR_PATH")
    shot: StringProperty()
    status: StringProperty()
    raw: PointerProperty(type=bpy.types.Image)
    photo: PointerProperty(type=bpy.types.Image)
    wire: PointerProperty(type=bpy.types.Object)
    plane: PointerProperty(type=bpy.types.Object)
    show_frame: BoolProperty()


class PW_OT_import(bpy.types.Operator, ImportHelper):
    bl_idname = "photo_walk.import_ply"
    bl_label = "Import Colored PLY"
    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})

    def execute(self, context):
        try:
            spatial.import_cloud(context, Path(self.filepath))
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PW_OT_walk(bpy.types.Operator):
    bl_idname = "photo_walk.walk"
    bl_label = "Start Walk"
    bl_description = "Walk with WASD. Press K to capture, Enter to exit navigation"

    @classmethod
    def poll(cls, context):
        return (
            context.scene.pw_cloud is not None
            and context.area is not None
            and context.area.type == "VIEW_3D"
            and context.area.as_pointer() != OVERVIEW
        )

    def execute(self, context):
        global WALK
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        space = context.space_data
        camera = context.scene.pw_camera
        if camera is None or space.region_3d.view_perspective != "CAMERA":
            camera = spatial.walk_camera(context.scene, space.region_3d.view_matrix.inverted())
        context.scene.camera = camera
        space.region_3d.view_perspective = "CAMERA"
        context.view_layer.update()
        region = next(region for region in context.area.regions if region.type == "WINDOW")
        try:
            if WALK is None:
                WALK = session.start(context.scene, spatial.camera_shot(context.scene, camera))
                WALK.sample()
            with context.temp_override(region=region):
                running = bpy.ops.view3d.walk("INVOKE_DEFAULT")
                if "RUNNING_MODAL" in running:
                    bpy.ops.photo_walk.walk_keys("INVOKE_DEFAULT")
                else:
                    self.report({"WARNING"}, "Blender Walk could not start.")
                    return {"CANCELLED"}
        except (ValueError, OSError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PW_OT_walk_keys(bpy.types.Operator):
    bl_idname = "photo_walk.walk_keys"
    bl_label = "Photo Walk Keys"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if WALK is None or (event.value == "PRESS" and event.type in {"RET", "NUMPAD_ENTER", "ESC", "RIGHTMOUSE", "LEFTMOUSE"}):
            return {"FINISHED", "PASS_THROUGH"}
        if event.type == "K" and event.value == "PRESS" and not event.is_repeat:
            bpy.ops.photo_walk.mark()
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


class PW_OT_mark(bpy.types.Operator):
    bl_idname = "photo_walk.mark"
    bl_label = "Capture View (K)"
    bl_description = "Mark the camera and capture visible points from the same view"

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return (
            scene.pw_cloud is not None and scene.pw_camera is not None and scene.camera == scene.pw_camera
            and (
                context.area is None or (
                    context.area.type == "VIEW_3D" and context.area.as_pointer() != OVERVIEW
                    and context.space_data.region_3d.view_perspective == "CAMERA"
                )
            )
        )

    def execute(self, context):
        global WALK
        scene = context.scene
        context.view_layer.update()
        shot = spatial.camera_shot(scene, scene.pw_camera)
        try:
            if WALK is None:
                WALK = session.start(scene, shot)
            label = f"View {len(scene.pw_markers) + 1:03d}"
            folder = WALK.folder / label.replace(" ", "-").lower()
            folder.mkdir()
            shot.update(
                id=folder.name, captured_at_unix_s=time.time(), walk_sample_index=WALK.sample(shot["camera_to_world"]),
            )
            WALK.add_mark(shot)
            marker = scene.pw_markers.add()
            marker.name, marker.folder, marker.shot = label, str(folder), json.dumps(shot)
            marker.wire = spatial.marker_object(scene, label, shot)
            marker.wire["photowalk_marker"] = shot["id"]
            scene.pw_marker_index = len(scene.pw_markers) - 1
            points, colors = spatial.read_points(scene.pw_cloud)
            try:
                capture.save_capture(folder, points, colors, shot)
            except ValueError as error:
                marker.status = str(error)
                self.report({"WARNING"}, marker.status)
                return {"FINISHED"}
            marker.raw = load_packed(folder / "point-preview.png", label + " - points")
            if not queue_photo(scene, marker):
                marker.status = "Point preview ready. Add a photo model config to generate."
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PW_OT_generate(bpy.types.Operator):
    bl_idname = "photo_walk.generate"
    bl_label = "Generate Photo"

    @classmethod
    def poll(cls, context):
        marker = marker_selected(context.scene)
        return bool(marker and marker.raw and not marker.photo and generation_config(context.scene)
                    and folder_for(marker) not in QUEUE.pending_folders())

    def execute(self, context):
        try:
            queue_photo(context.scene, marker_selected(context.scene))
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PW_OT_photo_frame(bpy.types.Operator):
    bl_idname = "photo_walk.photo_frame"
    bl_label = "Toggle Photo in Marker"

    @classmethod
    def poll(cls, context):
        marker = marker_selected(context.scene)
        return bool(marker and marker.photo and marker.wire)

    def execute(self, context):
        marker = marker_selected(context.scene)
        marker.show_frame = not marker.show_frame
        if marker.show_frame:
            display_photo(marker, marker.photo)
        elif marker.plane is not None:
            marker.plane.hide_viewport = True
        return {"FINISHED"}


class PW_OT_open_image(bpy.types.Operator):
    bl_idname = "photo_walk.open_image"
    bl_label = "Open Marker Image"
    raw: BoolProperty(default=False)

    def execute(self, context):
        marker = marker_selected(context.scene)
        image = (marker.raw if self.raw else marker.photo) if marker else None
        if image is None:
            return {"CANCELLED"}
        previous = set(context.window_manager.windows)
        bpy.ops.wm.window_new()
        opened = next(window for window in context.window_manager.windows if window not in previous)
        area = max(opened.screen.areas, key=lambda item: item.width * item.height)
        area.type = "IMAGE_EDITOR"
        area.spaces.active.image = image
        region = next(part for part in area.regions if part.type == "WINDOW")
        with context.temp_override(window=opened, area=area, region=region):
            bpy.ops.image.view_all(fit_view=True)
        return {"FINISHED"}


class PW_OT_export_photo(bpy.types.Operator, ExportHelper):
    bl_idname = "photo_walk.export_photo"
    bl_label = "Export Photo"
    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})
    image_name: StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        marker = marker_selected(context.scene)
        return bool(marker and marker.photo)

    def invoke(self, context, event):
        marker = marker_selected(context.scene)
        self.image_name = marker.photo.name
        self.filepath = marker.name.lower().replace(" ", "-") + ".png"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        marker = marker_selected(context.scene)
        image = bpy.data.images.get(self.image_name) if self.image_name else marker.photo
        if image is None or image.packed_file is None:
            self.report({"ERROR"}, "This marker has no packed photo.")
            return {"CANCELLED"}
        try:
            Path(bpy.path.ensure_ext(self.filepath, ".png")).write_bytes(image.packed_file.data)
        except OSError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PW_OT_finish(bpy.types.Operator):
    bl_idname = "photo_walk.finish"
    bl_label = "Finish and Save Walk"

    @classmethod
    def poll(cls, context):
        return WALK is not None

    def execute(self, context):
        finish_walk()
        return {"FINISHED"}


def finish_walk():
    global WALK
    if WALK is not None:
        WALK.finish()
        WALK.scene.pw_last_session = str(WALK.folder)
        WALK = None


class PW_OT_replay(bpy.types.Operator):
    bl_idname = "photo_walk.replay"
    bl_label = "Replay Saved Walk"

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return bool(scene.pw_last_session and WALK is None and scene.pw_camera and context.area
                    and context.area.type == "VIEW_3D")

    def execute(self, context):
        scene = context.scene
        path = Path(bpy.path.abspath(scene.pw_last_session)) / "camera_samples.npz"
        if not path.is_file():
            self.report({"ERROR"}, f"Walk session not found: {path}")
            return {"CANCELLED"}
        camera = bpy.data.objects.new("Photo Walk replay", scene.pw_camera.data.copy())
        scene.collection.objects.link(camera)
        camera.rotation_mode = "QUATERNION"
        with np.load(path, allow_pickle=False) as saved:
            seconds = saved["model_time_s"]
            poses = saved["camera_to_world"]
        previous = None
        for second, pose in zip(seconds, poses):
            matrix = Matrix(pose.tolist()) @ spatial.CV_TO_BLENDER
            orientation = matrix.to_quaternion()
            if previous is not None:
                orientation.make_compatible(previous)
            camera.location, camera.rotation_quaternion = matrix.translation, orientation
            previous = orientation
            frame = float(second * session.FPS + 1)
            camera.keyframe_insert(data_path="location", frame=frame)
            camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        animation = camera.animation_data
        channelbag = action_get_channelbag_for_slot(animation.action, animation.action_slot)
        for curve in channelbag.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
        scene.camera = camera
        scene.render.fps = session.FPS
        scene.frame_start, scene.frame_end = 1, int(np.ceil(seconds[-1] * session.FPS + 1))
        scene.frame_set(1)
        context.space_data.region_3d.view_perspective = "CAMERA"
        if not context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
        return {"FINISHED"}


class PW_OT_overview(bpy.types.Operator):
    bl_idname = "photo_walk.overview"
    bl_label = "Open Overview"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.pw_cloud and context.area and context.area.type == "VIEW_3D"
                    and context.area.as_pointer() != OVERVIEW)

    def execute(self, context):
        global OVERVIEW
        main_area = context.area
        other = [area for area in context.screen.areas if area.type == "VIEW_3D" and area != main_area]
        if not other:
            bpy.ops.screen.area_split(direction="VERTICAL", factor=.55)
            other = [area for area in context.screen.areas if area.type == "VIEW_3D" and area != main_area]
        if not other:
            self.report({"WARNING"}, "Split a second 3D View to use as the overview.")
            return {"CANCELLED"}
        area = max(other, key=lambda item: item.x)
        OVERVIEW = area.as_pointer()
        space = area.spaces.active
        xyz, _ = spatial.read_points(context.scene.pw_cloud)
        low, high = np.percentile(xyz[::max(1, len(xyz) // 10000)], [2, 98], axis=0)
        space.region_3d.view_location = Vector((low + high) / 2)
        space.region_3d.view_rotation = Vector((-.6, .8, -1)).to_track_quat("-Z", "Y")
        space.region_3d.view_distance = max(float(np.linalg.norm(high - low)), .5)
        space.region_3d.view_perspective = "PERSP"
        space.shading.type = "MATERIAL"
        space.show_region_ui = False
        return {"FINISHED"}


class PW_OT_nudge(bpy.types.Operator):
    bl_idname = "photo_walk.nudge"
    bl_label = "Nudge Camera by 3 Degrees"
    direction: StringProperty()

    @classmethod
    def poll(cls, context):
        return bool(context.scene.pw_camera and context.scene.camera == context.scene.pw_camera
                    and context.area and context.area.type == "VIEW_3D" and context.area.as_pointer() != OVERVIEW
                    and context.space_data.region_3d.view_perspective == "CAMERA")

    def execute(self, context):
        camera = context.scene.pw_camera
        angle = radians(3 if self.direction in {"LEFT", "UP"} else -3)
        if self.direction in {"LEFT", "RIGHT"}:
            camera.rotation_quaternion = Quaternion((0, 0, 1), angle) @ camera.rotation_quaternion
        else:
            camera.rotation_quaternion = camera.rotation_quaternion @ Quaternion((1, 0, 0), angle)
        return {"FINISHED"}


class PW_UL_markers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname):
        layout.label(text=item.name, icon="IMAGE_DATA" if item.photo else "CAMERA_DATA")


class PW_PT_panel(bpy.types.Panel):
    bl_label = "Point Cloud Photo Walk"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Photo Walk"

    def draw(self, context):
        layout, scene = self.layout, context.scene
        layout.operator("photo_walk.import_ply", icon="IMPORT")
        if scene.pw_cloud is None:
            return
        layout.prop(scene, "pw_config")
        if not bpy.data.filepath:
            layout.prop(scene, "pw_output")
        row = layout.row(align=True)
        row.operator("photo_walk.walk", icon="VIEW_CAMERA")
        row.operator("photo_walk.overview", text="", icon="SPLIT_VERTICAL")
        row = layout.row(align=True)
        row.operator("photo_walk.mark", icon="CAMERA_DATA")
        row.operator("photo_walk.finish", text="", icon="FILE_TICK")
        if WALK is not None:
            layout.label(text=f"{len(WALK.poses)} recorded poses")
        elif scene.pw_last_session:
            layout.operator("photo_walk.replay", icon="PLAY")
        layout.template_list("PW_UL_markers", "", scene, "pw_markers", scene, "pw_marker_index", rows=3)
        marker = marker_selected(scene)
        if marker is None:
            return
        layout.label(text=marker.status)
        if marker.raw:
            layout.operator("photo_walk.open_image", text="Point Preview", icon="IMAGE_DATA").raw = True
        if marker.photo:
            layout.operator("photo_walk.open_image", text="Open Photo", icon="IMAGE_DATA")
            layout.operator("photo_walk.photo_frame", text="Hide in Marker" if marker.show_frame else "Show in Marker")
            layout.operator("photo_walk.export_photo", icon="EXPORT")
        else:
            layout.operator("photo_walk.generate", icon="RENDER_STILL")


def draw_overview():
    global SHADER
    context = bpy.context
    if context.area is None or context.area.as_pointer() != OVERVIEW:
        return
    if SHADER is None:
        SHADER = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    state = gpu.state.depth_test_get()
    gpu.state.depth_test_set("NONE")

    def lines(positions, style, color, width):
        SHADER.bind()
        SHADER.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        SHADER.uniform_float("lineWidth", width)
        SHADER.uniform_float("color", color)
        batch_for_shader(SHADER, style, {"pos": positions}).draw(SHADER)

    try:
        for marker in context.scene.pw_markers:
            if marker.wire is not None:
                world = marker.wire.matrix_world
                vertices = [world @ marker.wire.data.vertices[i].co for edge in spatial.EDGES for i in edge]
                lines(vertices, "LINES", spatial.MARK_COLOR, 2.0)
        if WALK is not None and WALK.scene == context.scene:
            if len(WALK.poses) > 1:
                points = [(p[0][3], p[1][3], p[2][3]) for p in WALK.poses]
                lines(points, "LINE_STRIP", (.05, .85, 1, 1), 2.5)
            camera = WALK.scene.pw_camera
            frame = spatial.corners(spatial.camera_shot(WALK.scene, camera), .65)
            verts = [camera.location, *(camera.matrix_world @ Vector(point) for point in frame)]
            lines([verts[i] for edge in spatial.EDGES for i in edge], "LINES", (.72, 1, .35, 1), 2.0)
    finally:
        gpu.state.depth_test_set(state)


def tick():
    QUEUE.advance()
    pending = QUEUE.pending_folders()
    if WALK is not None:
        WALK.sample()
    changed = False
    for scene in bpy.data.scenes:
        for marker in scene.pw_markers:
            status = marker.status
            check_photo(marker, pending)
            changed |= status != marker.status
    for window in bpy.context.window_manager.windows:
        follow_selection(window, window.view_layer.objects.active)
        for area in window.screen.areas:
            if area.type == "VIEW_3D" and (WALK is not None or pending or changed):
                area.tag_redraw()
    return .04 if WALK is not None else .3


@persistent
def before_load(_):
    global OVERVIEW
    finish_walk()
    OVERVIEW = None
    ACTIVE_OBJECTS.clear()


CLASSES = (
    PW_Marker, PW_OT_import, PW_OT_walk, PW_OT_walk_keys, PW_OT_mark, PW_OT_generate, PW_OT_photo_frame,
    PW_OT_open_image, PW_OT_export_photo, PW_OT_finish, PW_OT_replay, PW_OT_overview, PW_OT_nudge, PW_UL_markers, PW_PT_panel,
)


def register():
    global DRAW
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.pw_cloud = PointerProperty(type=bpy.types.Object)
    bpy.types.Scene.pw_camera = PointerProperty(type=bpy.types.Object)
    bpy.types.Scene.pw_markers = CollectionProperty(type=PW_Marker)
    bpy.types.Scene.pw_marker_index = IntProperty(default=-1)
    bpy.types.Scene.pw_output = StringProperty(
        name="Session Folder", subtype="DIR_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    bpy.types.Scene.pw_config = StringProperty(
        name="Photo Model Config", subtype="FILE_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    bpy.types.Scene.pw_last_session = StringProperty(subtype="DIR_PATH")
    bpy.app.handlers.load_pre.append(before_load)
    bpy.app.timers.register(tick, persistent=True)
    if not bpy.app.background:
        DRAW = bpy.types.SpaceView3D.draw_handler_add(draw_overview, (), "WINDOW", "POST_VIEW")
    keys = bpy.context.window_manager.keyconfigs.addon
    if keys is not None:
        view = keys.keymaps.new(name="3D View", space_type="VIEW_3D")
        KEYMAP.append((view, view.keymap_items.new("photo_walk.mark", "K", "PRESS", head=True)))
        frames = keys.keymaps.new(name="Frames", space_type="EMPTY")
        for direction in ("LEFT", "RIGHT", "UP", "DOWN"):
            item = frames.keymap_items.new("photo_walk.nudge", direction + "_ARROW", "PRESS", repeat=True, head=True)
            item.properties.direction = direction
            KEYMAP.append((frames, item))


def unregister():
    global DRAW
    for keymap, item in KEYMAP:
        keymap.keymap_items.remove(item)
    KEYMAP.clear()
    if DRAW is not None:
        bpy.types.SpaceView3D.draw_handler_remove(DRAW, "WINDOW")
        DRAW = None
    bpy.app.timers.unregister(tick)
    bpy.app.handlers.load_pre.remove(before_load)
    finish_walk()
    for name in ("pw_cloud", "pw_camera", "pw_markers", "pw_marker_index", "pw_output", "pw_config", "pw_last_session"):
        delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
