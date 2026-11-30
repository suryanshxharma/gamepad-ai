import pytest
from gamepad_ai.agents.speedrunner import MarioSpeedrunner

def test_speedrunner_initialization():
    agent = MarioSpeedrunner()
    assert agent.step == 0
    assert agent.max_x == 0
    assert len(agent.jump_windows) > 0

def test_speedrunner_action_logic():
    agent = MarioSpeedrunner()
    # At start, should be sprint
    act, status = agent.get_action(40, 79)
    assert act == 3
    assert status == "B-DASH FULL SPRINT"

    # In Goomba 1 jump window (267..292)
    act, status = agent.get_action(270, 79)
    assert act == 4
    assert status == "SPRINT JUMP"
