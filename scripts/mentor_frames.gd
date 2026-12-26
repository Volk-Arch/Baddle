extends SceneTree
## Render the city's actual toys in isolation. Only RGB reaches the probe.
## Run via scripts/mentor_probe.py --prepare from the Baddle checkout.

const Furniture = preload("res://furnish.gd")
const VIEWS = [
	# Set, ball finish, cube finish, relative scale, azimuth, elevation.
	["train", "ffa51c", "e74933", 1.00, -21.0, 12.0],
	["test", "19a68f", "9168c3", 0.93, 30.0, 20.0],
	["test2", "e74933", "ffa51c", 0.84, -36.0, 18.0],
]

func _initialize():
	call_deferred("render")

func render():
	var args := OS.get_cmdline_user_args()
	if args.size() != 1 or not DirAccess.dir_exists_absolute(args[0]):
		push_error("Expected the output directory after --")
		quit(1)
		return
	var viewport := SubViewport.new()
	viewport.size = Vector2i(192, 192)
	viewport.msaa_3d = Viewport.MSAA_4X
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	root.add_child(viewport)
	var room := Furniture.new()
	viewport.add_child(room)
	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 0.32
	camera.position = Vector3(0, 0, 1)
	camera.environment = Environment.new()
	camera.environment.background_mode = Environment.BG_COLOR
	camera.environment.background_color = Color("808080")
	camera.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	camera.environment.ambient_light_color = Color("fff6ed")
	camera.environment.ambient_light_energy = 0.51
	room.add_child(camera)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-54,-38,0)
	sun.light_color = Color("fff1d7")
	sun.light_energy = 0.44
	room.add_child(sun)
	for view in VIEWS:
		for index in 2:
			var kind := "ball" if index == 0 else "cube"
			var diameter := 0.226 if index == 0 else 0.174
			var item: RigidBody3D = room.toy(Vector3.ZERO, diameter * view[3],
					view[index + 1], "ball" if index == 0 else "box")
			item.freeze = true
			item.rotation_degrees = Vector3(view[5], view[4], 0)
			await RenderingServer.frame_post_draw
			var image := viewport.get_texture().get_image()
			var path := args[0].path_join("%s_%s.png" % [kind, view[0]])
			if image == null or image.save_png(path) != OK:
				push_error("Could not render " + path)
				quit(1)
				return
			item.free()
	quit()
