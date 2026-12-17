"""Tracks, physics, sensors and the race itself."""

from __future__ import annotations

import pytest
import torch

from racing_lab.world.car import GRIP, TOP_SPEED, drive
from racing_lab.world.demo_driver import demonstrate
from racing_lab.world.levels import LEVELS
from racing_lab.world.race import TIME_LIMIT, Race
from racing_lab.world.rewards import CRASH, REWARDS
from racing_lab.world.sensors import (
    CHANGE_SCALE,
    FEATURES,
    MIDDLE,
    MOMENT_STEPS,
    SENSOR_ANGLES,
    SENSOR_RANGE,
    distances_to_discs,
    distances_to_walls,
)
from racing_lab.world.track import random_track

CPU = torch.device("cpu")


def race_on(level: int, cars: int = 8, random_start: bool = False, reward: str = "progress") -> Race:
    spec = LEVELS[level]
    return Race(spec.tracks, spec.obstacles, REWARDS[reward], cars, 1, CPU, random_start)


@pytest.mark.parametrize("level", LEVELS.values(), ids=lambda level: level.name)
def test_walls_keep_their_distance_on_every_track(level):
    for track in level.tracks + level.unseen_tracks:
        assert track.wall_clearance() > 0.97 * track.half_width


def test_same_seed_gives_the_same_random_track():
    assert torch.equal(random_track(5, 4.5).centre, random_track(5, 4.5).centre)
    assert not torch.equal(random_track(5, 4.5).centre, random_track(6, 4.5).centre)


def test_unseen_tracks_are_not_training_tracks():
    level = LEVELS[6]

    assert not {t.name for t in level.tracks} & {t.name for t in level.unseen_tracks}


def test_car_turns_less_at_high_speed():
    speed = torch.tensor([6.0, TOP_SPEED])
    full_left = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    _, heading, speed = drive(torch.zeros(2, 2), torch.zeros(2), speed, full_left)

    sideways = heading / 0.1 * speed  # turning rate times speed
    assert float(heading[0]) > float(heading[1])
    assert float(sideways.max()) <= GRIP * 1.001


def test_car_never_drives_backwards():
    _, _, speed = drive(torch.zeros(1, 2), torch.zeros(1), torch.zeros(1), torch.tensor([[0.0, -1.0]]))

    assert float(speed) == 0


def test_wall_sensor_measures_a_known_distance():
    origin = torch.zeros(1, 2)
    rays = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    wall_start, wall_step = torch.tensor([[[7.0, -5.0]]]), torch.tensor([[[0.0, 10.0]]])

    distance = distances_to_walls(origin, rays, wall_start, wall_step)

    assert distance.tolist() == [[7.0, 50.0]]


@pytest.mark.parametrize("level", [1, 2, 3, 6])
def test_every_sensor_ray_ends_on_a_wall(level):
    race = race_on(level, cars=64, random_start=True)
    distance = race.observe()[:, :-1] * SENSOR_RANGE
    angle = race.heading[:, None] + race.sensor_angles
    ends = race.position[:, None] + distance[..., None] * torch.stack((angle.cos(), angle.sin()), dim=-1)

    from_centre = torch.cdist(ends, race.centre).amin(-1)

    touching = distance < SENSOR_RANGE
    error = (from_centre - race.half_width[:, None]).abs()[touching]
    assert float(error.max()) < 0.5  # metres; stations are up to 3.6 m apart, so this cannot be exact


def test_obstacle_sensor_measures_to_the_edge():
    rays = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])

    distance = distances_to_discs(torch.zeros(1, 2), rays, torch.tensor([[[10.0, 0.0]]]), radius=2.0)

    assert distance.tolist() == [[8.0, 50.0]]


def test_crossing_the_start_line_counts_as_a_small_step():
    race = race_on(1, cars=1)
    race.position = race.centre[:, -1].clone()
    race.heading = torch.atan2(race.tangent[:, -1, 1], race.tangent[:, -1, 0])
    race.speed = torch.full((1,), TOP_SPEED)
    race.lap_position = race.locate()[0]

    gained = sum(float(race.step(torch.zeros(1, 2)).progress) for _ in range(3))

    assert 5 < gained < 7


def test_driving_into_the_wall_is_a_crash_and_costs_points():
    race = race_on(1, cars=4)
    crashed = torch.zeros(4, dtype=torch.bool)

    for _ in range(100):
        result = race.step(torch.tensor([[-1.0, 1.0]]).expand(4, 2))
        assert torch.all(result.reward[result.crashed] == CRASH)
        crashed |= result.crashed

    assert crashed.all()


def test_restart_only_moves_the_selected_cars():
    race = race_on(2, cars=2, random_start=True)
    before = race.position.clone()

    race.restart(torch.tensor([True, False]))

    assert not torch.equal(race.position[0], before[0])
    assert torch.equal(race.position[1], before[1])


@pytest.mark.parametrize("level", LEVELS)
def test_no_car_starts_in_a_crash(level):
    race = race_on(level, cars=256, random_start=True)

    result = race.step(torch.zeros(256, 2))

    assert not result.crashed.any()


def test_cars_do_not_all_time_out_together():
    race = race_on(1, cars=64, random_start=True)

    assert len(race.age.unique()) > 10
    assert int(race.age.max()) < TIME_LIMIT


def test_obstacles_move_on_level_5_only():
    for level, moves in ((4, False), (5, True)):
        race = race_on(level)
        before = race.obstacles()
        race.step(torch.zeros(8, 2))
        assert torch.equal(before, race.obstacles()) is not moves


def test_parked_car_earns_only_with_the_survival_reward():
    earned = {name: float(race_on(1, reward=name).step(torch.zeros(8, 2)).reward.sum()) for name in REWARDS}

    assert earned["survival"] > 0
    assert earned["progress"] == pytest.approx(0, abs=1e-4)
    assert earned["speed"] == 0


@pytest.mark.parametrize("level", LEVELS)
def test_instructor_finishes_every_level(level):
    race = race_on(level, cars=16)
    distance = torch.zeros(16)

    for _ in range(400):
        result = race.step(demonstrate(race))
        assert not result.crashed.any()
        distance += result.progress

    assert torch.all(distance > race.length)


def test_memory_shows_earlier_moments_but_never_those_before_a_restart():
    race = Race(LEVELS[2].tracks, (), REWARDS["progress"], 2, 1, CPU, looks_back=1)
    seen = []
    for _ in range(MOMENT_STEPS + 1):
        seen.append(race.observe())
        race.step(torch.zeros(2, 2))

    race.restart(torch.tensor([False, True]))
    now = race.observe()

    change = CHANGE_SCALE * (now[0, :FEATURES] - seen[1][0, :FEATURES])
    torch.testing.assert_close(now[0, FEATURES:], MIDDLE + change)
    assert (now[1, FEATURES:] == MIDDLE).all()


def test_evening_out_removes_the_advantage_of_an_easy_track():
    race = Race(LEVELS[6].tracks[:2], (), REWARDS["progress"], 4, 1, CPU)

    assert race.even_out(torch.tensor([10.0, 1.0, 12.0, 3.0])).tolist() == [5.5, 5.5, 7.5, 7.5]


def test_cars_on_a_shared_road_see_each_other_and_the_one_behind_crashes():
    race = Race(LEVELS[2].tracks, (), REWARDS["progress"], 3, 1, CPU, random_start=False, rivals=1, grid=True)
    front = race.position[0] + 5 * torch.stack((race.heading[0].cos(), race.heading[0].sin()))
    race.position[1], race.heading[1] = front, race.heading[0]
    ahead = SENSOR_ANGLES.index(0)

    assert float(race.observe()[0, ahead]) * SENSOR_RANGE == pytest.approx(4, abs=0.01)

    race.position[1] = race.position[0] + 0.3 * (front - race.position[0])
    race.attempt += 100
    crashed = race.step(torch.zeros(3, 2)).crashed

    assert crashed.tolist() == [True, False, False]  # the third car has no rival, its group is not full
    assert race.out.tolist() == [True, False, False]


def test_put_back_car_stands_on_the_road_and_is_in_the_race_again():
    race = Race(LEVELS[2].tracks, (), REWARDS["progress"], 2, 1, CPU, random_start=False, rivals=1, grid=True)
    race.position[0] += 100
    race.step(torch.zeros(2, 2))

    race.put_back(torch.tensor([True, False]))

    assert not race.out.any()
    assert float(race.speed[0]) == 0
    assert float(race.locate()[1][0].abs()) < 0.5


def test_every_track_of_all_courses_keeps_its_own_obstacles():
    level = LEVELS[8]
    race = Race(level.tracks, level.obstacles, REWARDS["progress"], len(level.tracks), 1, CPU)

    on_the_road = (race.obstacles().abs().amax(-1) < 1000).sum(1).tolist()

    assert on_the_road == [0, 0, 0, 6, 5, 0, 0, 0, 0, 0]
    assert [level.course_of(track) for track in range(6)] == [1, 2, 3, 4, 5, None]
    assert demonstrate(race).isfinite().all()
