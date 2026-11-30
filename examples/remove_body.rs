use jelly_physics::{World, nearest_point, point_in_polygon};
use macroquad::prelude::*;

#[macroquad::main(window_conf)]
async fn main() {
    rand::srand(macroquad::miniquad::date::now() as u64);

    let mut world = World::default();
    world.bounds_material.elasticity = 0.6;
    let square = [
        vec2(-0.4, -0.4),
        vec2(0.4, -0.4),
        vec2(0.4, 0.4),
        vec2(-0.4, 0.4),
    ];
    for i in 0..10 {
        let x = rand::gen_range(2.0, 14.0);
        let y = 2.0 + i as f32 * 0.6;
        world.add_body(&square, vec2(x, y), 1.0);
    }

    let camera = Camera2D::from_display_rect(Rect::new(0.0, 0.0, 16.0, 9.0));

    loop {
        clear_background(BLACK);

        let (mx, my) = mouse_position();
        let mouse_world = camera.screen_to_world(vec2(mx, my));

        grab(&mut world, mouse_world);
        if is_key_pressed(KeyCode::A) {
            world.add_body(&square, mouse_world, 1.0);
        }
        if is_mouse_button_pressed(MouseButton::Right) {
            let hit = world
                .bodies
                .iter()
                .find(|&(_, body)| point_in_polygon(mouse_world, world.body_points(body)))
                .map(|(key, _)| key);

            if let Some(key) = hit {
                world.remove_body(key);
            }
        }

        set_camera(&camera);
        for body in world.bodies.values() {
            let points = world.body_points(body);
            for (i, a) in points.iter().enumerate() {
                let b = &points[(i + 1) % points.len()];
                draw_line(
                    a.position.x,
                    a.position.y,
                    b.position.x,
                    b.position.y,
                    0.05,
                    GREEN,
                );
            }
            for p in points {
                draw_circle(p.position.x, p.position.y, 0.06, WHITE);
            }
        }

        set_default_camera();
        draw_text(
            &format!(
                "boxes {}   A: add box   Right click: remove box   Mouse: grab a point",
                world.bodies.len()
            ),
            10.0,
            20.0,
            20.0,
            WHITE,
        );

        world.step(get_frame_time());
        next_frame().await
    }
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
