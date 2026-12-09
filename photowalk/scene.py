"""Blender objects and camera calibration for the walk."""

import bpy
from mathutils import Matrix, Vector
import numpy as np


CV_TO_BLENDER = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
MARK_COLOR = (1.0, 0.33, 0.045, 1.0)
EDGES = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))


def read_points(obj):
    mesh = obj.data
    xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    field = mesh.color_attributes.active_color
    if field is None or field.domain != "POINT":
        raise ValueError("The PLY needs a color attribute on its vertices.")
    colors = np.empty((len(xyz), 4), dtype=np.float32)
    field.data.foreach_get("color_srgb", colors.ravel())
    transform = np.asarray(obj.matrix_world, dtype=np.float32)
    return xyz @ transform[:3, :3].T + transform[:3, 3], np.uint8(np.clip(colors[:, :3], 0, 1) * 255 + .5)


def import_cloud(context, path):
    bpy.ops.wm.ply_import(filepath=str(path), import_colors="SRGB")
    obj = context.view_layer.objects.active
    if obj is None or obj.type != "MESH":
        raise ValueError("Blender did not import a PLY mesh.")
    if not obj.data.vertices or obj.data.polygons or obj.data.edges:
        raise ValueError("Select a colored PLY containing loose vertices.")
    xyz, _ = read_points(obj)
    field = obj.data.color_attributes.active_color
    low, high = np.percentile(xyz[::max(1, len(xyz) // 10000)], [2, 98], axis=0)
    radius = max(float(np.linalg.norm(high - low)) / 1000.0, .001)
    material = bpy.data.materials.new("Photo Walk point color")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = field.name
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(attribute.outputs["Color"], emission.inputs["Color"])
    material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
    group = bpy.data.node_groups.new("Photo Walk samples", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source = group.nodes.new("NodeGroupInput")
    points = group.nodes.new("GeometryNodeMeshToPoints")
    points.inputs["Radius"].default_value = radius
    apply = group.nodes.new("GeometryNodeSetMaterial")
    apply.inputs["Material"].default_value = material
    target = group.nodes.new("NodeGroupOutput")
    group.links.new(source.outputs["Geometry"], points.inputs["Mesh"])
    group.links.new(points.outputs["Points"], apply.inputs["Geometry"])
    group.links.new(apply.outputs["Geometry"], target.inputs["Geometry"])
    obj.modifiers.new("Point color display", "NODES").node_group = group
    obj.select_set(False)
    obj.hide_select = True
    context.scene.pw_cloud = obj
    context.scene.view_settings.view_transform = "Standard"
    if context.area and context.area.type == "VIEW_3D":
        view = context.space_data
        view.shading.type = "MATERIAL"
        view.region_3d.view_location = Vector((low + high) / 2)
        view.region_3d.view_distance = max(float(np.linalg.norm(high - low)), .5)
    return obj


def walk_camera(scene, pose):
    camera = scene.pw_camera
    if camera is None:
        lens = bpy.data.cameras.new("Photo Walk lens")
        lens.sensor_fit = "HORIZONTAL"
        lens.lens = 28
        lens.clip_start = .03
        lens.clip_end = 100
        lens.passepartout_alpha = 1
        camera = bpy.data.objects.new("Photo Walk camera", lens)
        camera.rotation_mode = "QUATERNION"
        scene.collection.objects.link(camera)
        scene.pw_camera = camera
    camera.matrix_world = pose
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = 768, 512
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    return camera


def camera_shot(scene, camera):
    frame = camera.data.view_frame(scene=scene)
    width, height = scene.render.resolution_x, scene.render.resolution_y
    rays = [corner / -corner.z for corner in frame]
    left, right = min(ray.x for ray in rays), max(ray.x for ray in rays)
    bottom, top = min(ray.y for ray in rays), max(ray.y for ray in rays)
    fx, fy = width / (right - left), height / (top - bottom)
    return dict(
        camera_to_world=[list(row) for row in camera.matrix_world @ CV_TO_BLENDER],
        camera_convention="opencv_camera_to_world", width=width, height=height,
        K=[[fx, 0, -left * fx], [0, fy, top * fy], [0, 0, 1]],
        near=camera.data.clip_start, far=camera.data.clip_end,
    )


def corners(shot, distance):
    k = np.array(shot["K"])
    pixels = np.array([[0, 0, 1], [shot["width"], 0, 1],
                       [shot["width"], shot["height"], 1], [0, shot["height"], 1]])
    return (pixels @ np.linalg.inv(k).T) * [distance, -distance, -distance]


def marker_object(scene, name, shot):
    verts = [(0, 0, 0), *corners(shot, .55).tolist()]
    wire = bpy.data.meshes.new(name + " wire")
    wire.from_pydata(verts, EDGES, [])
    wire.update()
    obj = bpy.data.objects.new(name, wire)
    scene.collection.objects.link(obj)
    obj.matrix_world = Matrix(shot["camera_to_world"]) @ CV_TO_BLENDER
    obj.color, obj.show_in_front, obj.display_type = MARK_COLOR, True, "WIRE"
    obj.hide_render = True
    return obj


def mount_image(scene, marker, image, shot):
    plane = marker.plane
    if plane is None:
        plane = bpy.data.objects.new(marker.name + " photo", None)
        scene.collection.objects.link(plane)
        plane.empty_display_type = "IMAGE"
        plane.parent = marker.wire
        plane.hide_select = True
        plane.hide_render = True
        plane.empty_image_depth = "FRONT"
        plane.empty_image_side = "DOUBLE_SIDED"
        plane.show_empty_image_orthographic = True
        plane.show_empty_image_perspective = True
        plane.empty_image_offset = (-.5, -.5)
        frame = corners(shot, .55)
        plane.location = frame.mean(axis=0).tolist()
        plane.empty_display_size = float(max(np.ptp(frame, axis=0)))
        marker.plane = plane
    plane.data = image
    plane.hide_viewport = not marker.show_frame
