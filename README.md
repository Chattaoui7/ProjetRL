# Q-Learning Maze Solver

A reinforcement learning project that implements Q-learning to solve a randomly generated maze.

## Architecture

```
ProjetRL/
├── main.py          # Main entry point, Q-learning training & visualization
├── Env.py           # Maze environment class for RL interactions
├── README.md        # This file
└── .idea/           # IDE configuration (IntelliJ)
```

### Components

**main.py**
- Parameter configuration 
- Maze generation using sparse random matrix 
- Q-learning training loop
- Pygame visualization with animation

**Env.py**
- `MazeEnv` class: Defines the RL environment
  - `reset()`: Returns agent to start position
  - `step(action)`: Executes action, returns (next_state, reward, done)
- Actions: 0=Up, 1=Down, 2=Left, 3=Right
- Rewards: +10 for reaching goal, -1 for each step

## Workflow

1. **Maze Generation**: Creates NxN maze with random walls (density=0.32)
2. **Path Validation**: BFS ensures a valid path exists from START to GOAL
3. **Training**: Q-learning algorithm with:
   - Epsilon-greedy action selection
   - Q-value updates: Q(s,a) += α * (r + γ * max Q(s',a') - Q(s,a))
   - Epsilon decay for exploration
4. **Visualization**: Pygame animation shows the trained agent navigating the maze

## Requirements

```
numpy
scipy
pygame
```

## Usage

```bash
python main.py
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| N | 10 | Maze size (NxN) |
| ALPHA | 0.1 | Learning rate |
| GAMMA | 0.99 | Discount factor |
| EPSILON | 0.1 | Exploration rate |
| EPISODES | 1000 | Training episodes |
| DENSITY | 0.32 | Wall probability |
| MAX_STEPS | 100 | Max steps per episode |
