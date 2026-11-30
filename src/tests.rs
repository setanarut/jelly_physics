#[cfg(test)]
mod tests {
    use crate::*;
    use glam::Vec2;

    fn square() -> [Vec2; 4] {
        [
            vec2(-0.5, -0.5),
            vec2(0.5, -0.5),
            vec2(0.5, 0.5),
            vec2(-0.5, 0.5),
        ]
    }

    #[test]
    fn hanging_rope_keeps_segment_lengths() {
        let mut world = World::default();
        world.settings.gravity = vec2(0.0, -20.0);
        world.settings.air_drag = 0.0;

        let rope = world.add_straight_rope(vec2(8.0, 8.0), vec2(8.0, 2.0), 8, 1.0);
        let anchor = world.add_point(vec2(8.0, 8.0), Vec2::ZERO, 0.0);
        assert!(world.anchor_rope(rope, 0, anchor));
        world.ropes[rope].iterations = 8;

        for _ in 0..120 {
            world.fixed_step(1.0 / 60.0);
        }

        let current = world.ropes[rope].clone();
        for (i, &rest) in current.rest.iter().enumerate() {
            let a = world.points[current.first + i].position;
            let b = world.points[current.first + i + 1].position;
            assert!(
                a.distance(b) <= rest + 0.05,
                "segment {i} stretched to {} (rest {rest})",
                a.distance(b)
            );
        }
    }

    #[test]
    fn slack_rope_does_not_push_nodes_apart() {
        let mut world = World::default();
        world.settings.gravity = Vec2::ZERO;
        world.settings.world_bound_collisions = false;
        world.settings.body_collisions = false;

        let rope = world.add_rope(&[vec2(0.0, 5.0), vec2(1.0, 5.0)], 1.0);
        let first = world.ropes[rope].first;
        world.points[first + 1].position = vec2(0.5, 5.0);
        world.fixed_step(1.0 / 60.0);

        let distance = world.points[first]
            .position
            .distance(world.points[first + 1].position);
        assert!(distance < 0.6, "slack segment was pushed to {distance}");
    }

    #[test]
    fn rope_anchor_pulls_on_a_body() {
        let mut world = World::default();
        world.settings.gravity = Vec2::ZERO;
        world.settings.world_bound_collisions = false;
        world.settings.body_collisions = false;

        let body = world.add_body(&square(), vec2(5.0, 5.0), 1.0);
        let first = world.bodies[body].first;
        world.bodies[body].gas = 0.0;
        world.bodies[body].spring_k = 0.0;
        world.bodies[body].shape_matching_enabled = false;

        let rope = world.add_rope(&[vec2(1.0, 5.0), vec2(1.5, 5.0), vec2(2.0, 5.0)], 1.0);
        let static_anchor = world.add_point(vec2(1.0, 5.0), Vec2::ZERO, 0.0);
        assert!(world.anchor_rope(rope, 0, static_anchor));
        assert!(world.anchor_rope(rope, 2, first));

        for _ in 0..30 {
            world.fixed_step(1.0 / 60.0);
        }

        assert!(
            world.points[first].position.x < 4.0,
            "body point was not pulled: {:?}",
            world.points[first].position
        );
    }

    #[test]
    fn rope_node_is_pushed_out_of_a_body() {
        let mut world = World::default();
        world.settings.gravity = Vec2::ZERO;
        world.settings.world_bound_collisions = false;

        let body = world.add_body(&square(), vec2(5.0, 5.0), 0.0);
        let rope = world.add_rope(&[vec2(5.0, 5.0), vec2(1.0, 5.0)], 1.0);

        world.collide_bodies();

        assert!(!world.contacts.is_empty());
        let position = world.points[world.ropes[rope].first].position;
        assert!(
            position.y <= 4.5 + 1e-3,
            "rope node stayed inside the body: {position:?}"
        );
        assert_eq!(
            world.points[world.bodies[body].first].position,
            vec2(4.5, 4.5)
        );
    }

    #[test]
    fn remove_body_fixes_rope_indices() {
        let mut world = World::default();
        let before = world.add_body(&square(), vec2(1.0, 3.0), 1.0);
        let rope = world.add_rope(&[vec2(8.0, 8.0), vec2(9.0, 8.0)], 1.0);
        let after = world.add_body(&square(), vec2(12.0, 3.0), 1.0);
        assert!(world.anchor_rope(rope, 1, world.bodies[after].first));

        assert!(world.remove_body(before));
        assert_eq!(world.ropes[rope].first, 0);
        assert_eq!(world.ropes[rope].anchors[0].target, 2);

        assert!(world.remove_body(after));
        assert!(world.ropes[rope].anchors.is_empty());
    }

    #[test]
    fn remove_rope_fixes_point_indices() {
        let mut world = World::default();
        world.add_body(&square(), vec2(1.0, 1.0), 1.0);
        let rope = world.add_rope(&[vec2(8.0, 8.0), vec2(9.0, 8.0)], 1.0);
        let after = world.add_body(&square(), vec2(12.0, 3.0), 1.0);
        world.grab.active = true;
        world.grab.point = 5;

        assert!(world.remove_rope(rope));
        assert_eq!(world.bodies[after].first, 4);
        assert!(!world.grab.active);
        assert!(!world.remove_rope(rope));
    }
}
