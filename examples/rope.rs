use jelly_physics::{World, nearest_point};
use macroquad::prelude::*;

#[macroquad::main(window_conf)]
async fn main() {
    let mut world = World::default();
    world.settings.air_drag = 0.002;
    setup_scene(&mut world);

    let camera = Camera2D::from_display_rect(Rect::new(0.0, 0.0, 16.0, 9.0));

    loop {
        clear_background(BLACK);

        let (mx, my) = mouse_position();
        let mouse_world = camera.screen_to_world(vec2(mx, my));
        grab(&mut world, mouse_world);

        set_camera(&camera);
        draw_world(&world);
        set_default_camera();

        draw_text(
            "Mouse: grab a point   (the rope drapes over the jelly ball and pulls the box)",
            10.0,
            20.0,
            20.0,
            WHITE,
        );

        world.step(get_frame_time());
        next_frame().await
    }
}

fn setup_scene(world: &mut World) {
    let ring: Vec<Vec2> = (0..14)
        .map(|i| Vec2::from_angle(i as f32 / 14.0 * std::f32::consts::TAU) * 1.2)
        .collect();
    let ball = world.add_body(&ring, vec2(7.0, 3.4), 2.0);
    world.bodies[ball].gas = 60.0;
    world.bodies[ball].spring_k = 250.0;
    world.bodies[ball].group = 1;
    let square = [
        vec2(-0.5, -0.5),
        vec2(0.5, -0.5),
        vec2(0.5, 0.5),
        vec2(-0.5, 0.5),
    ];
    let box_key = world.add_body(&square, vec2(12.5, 4.0), 2.0);
    world.bodies[box_key].gas = 20.0;
    world.bodies[box_key].spring_k = 500.0;
    world.bodies[box_key].group = 2;
    let knot_target = world.bodies[box_key].first;
    let start = vec2(3.0, 7.5);
    let end = world.points[knot_target].position;
    let nodes: Vec<Vec2> = (0..=20)
        .map(|i| {
            let t = i as f32 / 20.0;
            let y = start.y + (end.y - start.y) * t - (std::f32::consts::PI * t).sin() * 0.7;
            vec2(start.x + (end.x - start.x) * t, y)
        })
        .collect();
    let rope_key = world.add_rope(&nodes, 0.05);
    world.ropes[rope_key].group = 2;
    let pin = world.add_point(start, Vec2::ZERO, 0.0);
    world.anchor_rope(rope_key, 0, pin);
    world.anchor_rope(rope_key, 20, knot_target);
}

fn grab(world: &mut World, mouse: Vec2) {
    if is_mouse_button_pressed(MouseButton::Left) {
        if let Some(index) = nearest_point(&world.points, mouse, 0.5) {
            world.grab.active = true;
            world.grab.point = index;
            world.grab.target = mouse;
        }
    }
    if !is_mouse_button_down(MouseButton::Left) {
        world.grab.active = false;
    } else if world.grab.active {
        world.grab.target = mouse;
    }
}

fn draw_world(world: &World) {
    const THICKNESS: f32 = 0.05;

    for body in world.bodies.values() {
        let points = world.body_points(body);
        let color = if body.is_static(&world.points) {
            GRAY
        } else {
            GREEN
        };
        for (i, a) in points.iter().enumerate() {
            let b = &points[(i + 1) % points.len()];
            draw_line(
                a.position.x,
                a.position.y,
                b.position.x,
                b.position.y,
                THICKNESS,
                color,
            );
        }
        for point in points {
            draw_circle(point.position.x, point.position.y, 0.06, WHITE);
        }
    }

    for rope in world.ropes.values() {
        for i in 0..rope.rest.len() {
            let a = world.points[rope.first + i].position;
            let b = world.points[rope.first + i + 1].position;
            draw_line(a.x, a.y, b.x, b.y, THICKNESS, SKYBLUE);
        }
        for anchor in &rope.anchors {
            let from = world.points[rope.first + anchor.node].position;
            let to = world.points[anchor.target].position;
            draw_line(from.x, from.y, to.x, to.y, 0.02, YELLOW);
        }
        for index in rope.first..rope.first + rope.count {
            let position = world.points[index].position;
            draw_circle(position.x, position.y, 0.06, WHITE);
        }
    }

    if world.grab.active {
        if let Some(point) = world.points.get(world.grab.point) {
            let position = point.position;
            let target = world.grab.target;
            draw_line(position.x, position.y, target.x, target.y, 0.02, YELLOW);
            draw_circle(position.x, position.y, 0.07, RED);
        }
    }
}

fn window_conf() -> Conf {
    Conf {
        window_width: 854,
        window_height: 480,
        window_resizable: true,
        high_dpi: true,
        platform: miniquad::conf::Platform {
            linux_backend: miniquad::conf::LinuxBackend::WaylandWithX11Fallback,
            ..Default::default()
        },
        ..Default::default()
    }
}
