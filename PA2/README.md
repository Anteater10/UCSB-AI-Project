# PA2 — A* Search Agent

This project implements a grid-based game agent in Python using **A\*** search.

## Overview

The agent navigates a map by:
- identifying valid neighboring positions
- avoiding walls and blocked positions
- collecting nearby coins when available
- switching to goal-seeking behavior when no nearby coins are found
- selecting moves based on the next step in the computed path

## Features

- A* pathfinding with Manhattan distance heuristic
- path reconstruction from parent pointers
- collision-aware neighbor generation
- local coin prioritization within a search area
- simple finite-state behavior:
  - `collecting_coins`
  - `going_to_goal`

## File

- `agent_A.py` — A* search game agent

## Concepts Used

- A* search
- heuristics
- graph traversal
- path planning
- state-based agent logic
- grid navigation