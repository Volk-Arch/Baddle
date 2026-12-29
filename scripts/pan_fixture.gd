extends SceneTree
## External measuring apparatus. Exercise the real Godot head and muscles.
## No cameras, learner state, selected target, or controller live in this process.
const Scene = preload("res://room.gd")
const DT := 1.0 / 60.0
const N := 6

func _initialize():
    run.call_deferred()

func run():
    var room := Scene.new()
    root.add_child(room)
    room.set_physics_process(false)
    room.set_process(false)
    room.record_history = true
    var body := room.robot
    var index := body.ports.find("pan")
    if index < 0 or not room.start_servo({"effort":true, "loads":1, "muscles":true}):
        quit(2)
        return
    var transmission := body.ports.map(func(_name): return 1.)
    var path := OS.get_cmdline_user_args()[1]
    var current := 0
    while true:
        current += 1
        var req := path.path_join("request-%d" % current)
        var res := path.path_join("response-%d" % current)
        var limit := Time.get_ticks_msec()+300000
        var raw := ""
        while raw.is_empty():
            if Time.get_ticks_msec() > limit:
                quit(7)
                return
            if FileAccess.file_exists(req):
                var source := FileAccess.open(req, FileAccess.READ)
                if source:
                    raw = source.get_as_text()
                    source.close()
            if raw.is_empty():
                OS.delay_msec(1)
        var command := raw.strip_edges().split(" ")
        if command.size() != 2:
            break
        var drive := float(command[0])
        var gain := float(command[1])
        if gain == -2.:
            break
        if gain == -1.:
            body.head.rotation = Vector3(body.REST_TILT, 0., 0.)
            if not room.start_servo({"effort":true, "loads":1, "muscles":true}):
                quit(5)
                return
            respond(res, "reset")
            continue
        if not is_finite(drive) or absf(drive)>1. or not is_finite(gain) or gain<0. or gain>1.:
            quit(6)
            return
        body.intent[index] = drive
        transmission[index] = gain
        var sample := PackedFloat64Array()
        for tick in N:
            body.begin_tick()
            var v := body.regulate(DT, transmission)
            body.look({"pan":v[index], "tilt":0.}, DT)
            sample.append(body.senses(true)[index])
            sample.append(body.delivered[index])
            sample.append(body.muscles.power)
            sample.append(v[index])
        respond(res, Marshalls.raw_to_base64(sample.to_byte_array()))
    room.queue_free()
    quit()

func respond(path: String, message: String):
    var out := FileAccess.open(path+".part", FileAccess.WRITE)
    out.store_string(message+"!")
    out.close()
    DirAccess.rename_absolute(path+".part",path)
