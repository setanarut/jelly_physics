use jelly_physics::{
    Body, BodyId, BodyJoint, Material, World, make_regular_polygon, make_rounded_rectangle,
    mean_velocity, nearest_point,
};
use macroquad::prelude::*;

const VIRTUAL_WIDTH: u32 = 854;
const VIRTUAL_HEIGHT: u32 = 480;
const INITIAL_ZOOM: f32 = 0.2;
const MIN_ZOOM: f32 = 0.05;
const MAX_ZOOM: f32 = 2.0;
const ZOOM_SPEED: f32 = 1.0;
const DOTS: bool = true;
const PUSH_ACCEL: f32 = 8.0;

#[macroquad::main(window_conf)]
async fn main() {
    let mut world = World::default();
    world.settings.air_drag = 0.0;
    let chassis_id = setup_car_scene(&mut world);
    let (mut mesh_fill, mut mesh_tyres) = create_fill_meshes(&world, chassis_id);
    let render_target = render_target(VIRTUAL_WIDTH, VIRTUAL_HEIGHT);
    render_target.texture.set_filter(FilterMode::Linear);
    let aspect = VIRTUAL_WIDTH as f32 / VIRTUAL_HEIGHT as f32;
    let mut zoom = INITIAL_ZOOM;

    let mut camera = Camera2D {
        target: world.bounds.center(),
        zoom: vec2(zoom / aspect, zoom),
        render_target: Some(render_target.clone()),
        ..Default::default()
    };

    loop {
        let dt = get_frame_time();
        if is_key_down(KeyCode::W) {
            zoom *= 1.0 + ZOOM_SPEED * dt;
        }
        if is_key_down(KeyCode::S) {
            zoom /= 1.0 + ZOOM_SPEED * dt;
        }
        zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        camera.zoom = vec2(zoom / aspect, zoom);

        let window_width = screen_width();
        let window_height = screen_height();
        let scale =
            (window_width / VIRTUAL_WIDTH as f32).min(window_height / VIRTUAL_HEIGHT as f32);
        let canvas_width = VIRTUAL_WIDTH as f32 * scale;
        let canvas_height = VIRTUAL_HEIGHT as f32 * scale;
        let canvas_x = (window_width - canvas_width) * 0.5;
        let canvas_y = (window_height - canvas_height) * 0.5;

        let (mx, my) = mouse_position();
        let virtual_mouse = vec2((mx - canvas_x) / scale, (my - canvas_y) / scale);
        let camera_mouse = vec2(
            virtual_mouse.x * window_width / VIRTUAL_WIDTH as f32,
            virtual_mouse.y * window_height / VIRTUAL_HEIGHT as f32,
        );
        let mouse_world = camera.screen_to_world(camera_mouse);

        if is_mouse_button_pressed(MouseButton::Left) {
            if let Some(i) = nearest_point(&world.points, mouse_world, 0.5) {
                world.grab.active = true;
                world.grab.point = i;
                world.grab.target = mouse_world;
            }
        }
        if !is_mouse_button_down(MouseButton::Left) {
            world.grab.active = false;
        } else if world.grab.active {
            world.grab.target = mouse_world;
        }

        let mut throttle = 0.0;
        if is_key_down(KeyCode::Right) || is_key_down(KeyCode::D) {
            throttle += 1.0;
        }
        if is_key_down(KeyCode::Left) || is_key_down(KeyCode::A) {
            throttle -= 1.0;
        }

        drive(&mut world, chassis_id, throttle, dt);

        set_camera(&camera);

        clear_background(BLACK);
        draw_world(&world, &mut mesh_fill, &mut mesh_tyres);

        draw_rectangle_lines(
            world.bounds.min.x - 0.1,
            world.bounds.min.y - 0.1,
            world.bounds.max.x + 0.1,
            world.bounds.max.y + 0.1,
            0.1,
            RED,
        );

        set_default_camera();

        clear_background(BLACK);
        draw_texture_ex(
            &render_target.texture,
            canvas_x,
            canvas_y,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(canvas_width, canvas_height)),
                flip_y: true,
                ..Default::default()
            },
        );

        if let Some(chassis) = world.bodies.get(chassis_id) {
            let speed = mean_velocity(world.body_points(chassis)).x;
            let status = format!(
                "speed {:.1} m/s   chassis tilt {:.0} deg",
                speed,
                chassis.angle.to_degrees()
            );
            draw_text(&status, 10.0, 20.0, 20.0, WHITE);
        }
        draw_text(
            "Left/Right or A/D: drive   W/S: zoom   Mouse: grab a point",
            10.0,
            40.0,
            20.0,
            WHITE,
        );
        draw_text(&format!("zoom {:.3}", zoom), 10.0, 60.0, 20.0, WHITE);

        world.step(dt);
        next_frame().await
    }
}

fn setup_car_scene(world: &mut World) -> BodyId {
    world.settings.air_drag = 0.001;
    world.settings.body_collisions = true;
    let floor_shape = make_rounded_rectangle(Vec2::ZERO, 16., 1.);
    let floor_shape_id = world.add_body(&floor_shape, vec2(8., 0.), 0.0);
    world.bodies[floor_shape_id].material = 1;
    let bump2_shape = make_regular_polygon(Vec2::ZERO, 3., 24);
    let bump2_body_id = world.add_body(&bump2_shape, vec2(8., 5.7), 0.0);
    world.bodies[bump2_body_id].material = 1;
    let bump1_shape = make_regular_polygon(Vec2::ZERO, 3., 24);
    let bump1_body_id = world.add_body(&bump1_shape, vec2(8., -1.), 0.0);
    world.bodies[bump1_body_id].material = 1;
    let chassis_shape: [Vec2; 7] = [
        vec2(0.6, 0.0),
        vec2(2.4, 0.0),
        vec2(3.0, 0.35),
        vec2(2.5, 0.75),
        vec2(1.7, 1.25),
        vec2(0.5, 1.2),
        vec2(0.0, 0.5),
    ];

    let chassis_start = vec2(0.6, 1.1);
    let chassis_body_key = world.add_body(&chassis_shape, chassis_start, 1.0);
    let chassis_first_index = world.bodies[chassis_body_key].first;

    for axle in 0..2 {
        let tyre = add_tyre(world, chassis_start + chassis_shape[axle]);
        world.bodies[tyre].group = 2;
        world.joints.push(BodyJoint {
            point: chassis_first_index + axle,
            body: tyre,
            k: 1500.0,
            damping: 100.0,
        });
    }
    world.bodies[chassis_body_key].group = 1;
    world.bodies[chassis_body_key].material = 2;
    world.bodies[chassis_body_key].shape_matching_k = 500.;
    world.bodies[chassis_body_key].shape_matching_damping = 15.;
    world.bodies[chassis_body_key].spring_k = 500.;
    world.bodies[chassis_body_key].spring_damping = 15.;
    world.bodies[chassis_body_key].gas = 0.0;
    world.set_material_pair(
        2,
        1,
        Material {
            elasticity: 0.5,
            friction: 0.0,
        },
    );
    world.set_material_pair(
        1,
        1,
        Material {
            elasticity: 0.0,
            friction: 1.,
        },
    );
    world.set_group_collision(1, 2, false);
    world.set_group_collision(2, 2, true);
    chassis_body_key
}

fn add_tyre(world: &mut World, center: Vec2) -> BodyId {
    let ring: Vec<Vec2> = (0..12)
        .map(|i| {
            let angle = i as f32 / 12.0 * std::f32::consts::TAU;
            Vec2::from_angle(angle) * 0.45
        })
        .collect();
    let tyre_index = world.add_body(&ring, center, 1.0);
    world.bodies[tyre_index].max_spin = 100.0;
    world.bodies[tyre_index].shape_matching_enabled = true;
    world.bodies[tyre_index].shape_matching_k = 500.;
    world.bodies[tyre_index].shape_matching_damping = 25.;
    world.bodies[tyre_index].spring_k = 500.;
    world.bodies[tyre_index].spring_damping = 25.;
    world.bodies[tyre_index].material = 1;
    tyre_index
}

fn drive(world: &mut World, chassis_id: BodyId, throttle: f32, dt: f32) {
    for joint in &world.joints {
        if let Some(body) = world.bodies.get_mut(joint.body) {
            body.torque = -throttle * 40.0;
        }
    }

    if throttle == 0.0 {
        return;
    }
    let Some(chassis) = world.bodies.get(chassis_id) else {
        return;
    };
    let forward = Vec2::from_angle(chassis.angle);
    let dv = forward * throttle * PUSH_ACCEL * dt;
    let mut ranges = vec![(chassis.first, world.body_points(chassis).len())];
    for joint in &world.joints {
        if let Some(tyre) = world.bodies.get(joint.body) {
            ranges.push((tyre.first, world.body_points(tyre).len()));
        }
    }

    for (first, count) in ranges {
        for i in first..first + count {
            world.points[i].velocity += dv;
        }
    }
}

fn is_tyre(world: &World, body_key: BodyId) -> bool {
    world.joints.iter().any(|joint| joint.body == body_key)
}

fn empty_fill_mesh() -> Mesh {
    Mesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        texture: None,
    }
}
fn create_fill_meshes(world: &World, chassis_id: BodyId) -> (Mesh, Mesh) {
    let (mut mesh_fill, mut mesh_tyres) = (empty_fill_mesh(), empty_fill_mesh());
    for (key, body) in world.bodies.iter() {
        let tyre = is_tyre(world, key);
        let (mesh, fill_color) = if tyre {
            (&mut mesh_tyres, ORANGE)
        } else if key == chassis_id {
            (&mut mesh_fill, BLUE)
        } else {
            let edge_color = if body.is_static(&world.points) {
                GRAY
            } else {
                GREEN
            };
            (
                &mut mesh_fill,
                Color {
                    a: 0.3,
                    ..edge_color
                },
            )
        };

        let points = world.body_points(body);
        let base = mesh.vertices.len() as u16;
        mesh.vertices.push(Vertex::new(
            body.center.x,
            body.center.y,
            0.0,
            0.0,
            0.0,
            fill_color,
        ));
        for p in points {
            mesh.vertices.push(Vertex::new(
                p.position.x,
                p.position.y,
                0.0,
                0.0,
                0.0,
                fill_color,
            ));
        }
        for i in 0..points.len() {
            mesh.indices.push(base);
            mesh.indices.push(base + 1 + i as u16);
            mesh.indices
                .push(base + 1 + ((i + 1) % points.len()) as u16);
        }
    }
    (mesh_fill, mesh_tyres)
}
fn update_fill_mesh(world: &World, mesh: &mut Mesh, tyres: bool) {
    let mut v = 0;
    for (key, body) in world.bodies.iter() {
        if is_tyre(world, key) != tyres {
            continue;
        }
        let points = world.body_points(body);
        mesh.vertices[v].position = vec3(body.center.x, body.center.y, 0.0);
        for (i, p) in points.iter().enumerate() {
            mesh.vertices[v + 1 + i].position = vec3(p.position.x, p.position.y, 0.0);
        }
        v += 1 + points.len();
    }
}

fn draw_body_edges(world: &World, body: &Body, thickness: f32) {
    let points = world.body_points(body);
    let is_static = body.is_static(&world.points);
    let color = if is_static { GRAY } else { GREEN };
    for (i, a) in points.iter().enumerate() {
        let b = &points[(i + 1) % points.len()];
        draw_line(
            a.position.x,
            a.position.y,
            b.position.x,
            b.position.y,
            thickness,
            color,
        );
    }
    if DOTS && !is_static {
        for p in points {
            draw_circle(p.position.x, p.position.y, 0.06, WHITE);
        }
    }
}

fn draw_world(world: &World, mesh_fill: &mut Mesh, mesh_tyres: &mut Mesh) {
    let thickness = 0.05;
    update_fill_mesh(world, mesh_fill, false);
    update_fill_mesh(world, mesh_tyres, true);
    draw_mesh(mesh_fill);
    for (key, body) in world.bodies.iter() {
        if !is_tyre(world, key) {
            draw_body_edges(world, body, thickness);
        }
    }
    draw_mesh(mesh_tyres);
    for (key, body) in world.bodies.iter() {
        if is_tyre(world, key) {
            draw_body_edges(world, body, thickness);
        }
    }

    for joint in &world.joints {
        let Some(body) = world.bodies.get(joint.body) else {
            continue;
        };
        let from = world.points[joint.point].position;
        draw_line(
            from.x,
            from.y,
            body.center.x,
            body.center.y,
            thickness,
            ORANGE,
        );
    }
}

fn window_conf() -> Conf {
    Conf {
        window_width: VIRTUAL_WIDTH as i32,
        window_height: VIRTUAL_HEIGHT as i32,
        window_resizable: true,
        high_dpi: true,
        platform: miniquad::conf::Platform {
            linux_backend: miniquad::conf::LinuxBackend::WaylandWithX11Fallback,
            ..Default::default()
        },
        ..Default::default()
    }
}
