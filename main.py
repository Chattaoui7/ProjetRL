import numpy as np
from scipy import sparse
import Env
import pygame

# ---------------- PARAMETERS ----------------
N = 10
ALPHA = 0.1
GAMMA = 0.99
EPSILON = 0.1
EPISODES = 1000
DENSITY = 0.32
MAX_STEPS = 100

START = (0, 0)
GOAL = (9, 9)

# ---------------- MAZE ----------------
A = sparse.random(N, N, density=DENSITY, format='csr')
A.data[:] = 1
maze = A.toarray()

maze[START] = 0
maze[GOAL] = 0

def is_path_valid(maze, start, goal):
    """Check if a path exists from start to goal using BFS."""
    from collections import deque
    rows, cols = maze.shape
    visited = set()
    queue = deque([start])
    visited.add(start)
    
    while queue:
        r, c = queue.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (0 <= nr < rows and 0 <= nc < cols and 
                maze[nr, nc] == 0 and (nr, nc) not in visited):
                visited.add((nr, nc))
                queue.append((nr, nc))
    return False

if not is_path_valid(maze, START, GOAL):
    print("Warning: No valid path exists from START to GOAL. Regenerating maze...")
    while True:
        A = sparse.random(N, N, density=DENSITY, format='csr')
        A.data[:] = 1
        maze = A.toarray()
        maze[START] = 0
        maze[GOAL] = 0
        if is_path_valid(maze, START, GOAL):
            break

n_rows, n_cols = maze.shape
n_actions = 4

Q = np.zeros((n_rows, n_cols, n_actions))

# ---------------- ENV ----------------
env = Env.MazeEnv(maze, START, GOAL)

# ---------------- ACTION SELECTION ----------------
def choose_action(state):
    row, col = state
    if np.random.rand() < EPSILON:
        return np.random.randint(n_actions)
    else:
        return np.argmax(Q[row, col])

# ---------------- TRAINING ----------------
for episode in range(EPISODES):

    state = env.reset()
    done = False
    step_count = 0

    while not done and step_count < MAX_STEPS:

        action = choose_action(state)
        next_state, reward, done = env.step(action)

        r, c = state
        nr, nc = next_state

        Q[r, c, action] += ALPHA * (
            reward + GAMMA * np.max(Q[nr, nc]) - Q[r, c, action]
        )

        state = next_state
        step_count += 1

    EPSILON = max(0.01, EPSILON * 0.995)

print("Training Finished")

# ---------------- DISPLAY ----------------
pygame.init()
cell_size = 50
screen = pygame.display.set_mode((n_cols * cell_size, n_rows * cell_size))
pygame.display.set_caption("Q-Learning Maze")

clock = pygame.time.Clock()

def draw_maze(maze, screen, agent_pos, goal, cell_size):
    rows, cols = maze.shape

    for r in range(rows):
        for c in range(cols):
            rect = pygame.Rect(c*cell_size, r*cell_size, cell_size, cell_size)

            if maze[r, c] == 1:
                pygame.draw.rect(screen, (0,0,0), rect)
            else:
                pygame.draw.rect(screen, (255,255,255), rect)

            pygame.draw.rect(screen, (200,200,200), rect, 1)

    # Goal
    gr, gc = goal
    pygame.draw.rect(screen, (0,255,0),
                     pygame.Rect(gc*cell_size, gr*cell_size, cell_size, cell_size))

    # Agent
    ar, ac = agent_pos
    pygame.draw.rect(screen, (0,0,255),
                     pygame.Rect(ac*cell_size, ar*cell_size, cell_size, cell_size))

# ---------------- ANIMATION ----------------
state = env.reset()
done = False
running = True

while running and not done:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    action = np.argmax(Q[state[0], state[1]])
    next_state, reward, done = env.step(action)

    screen.fill((255,255,255))
    draw_maze(maze, screen, next_state, GOAL, cell_size)
    pygame.display.flip()

    state = next_state
    clock.tick(5)

pygame.quit()

policy = np.argmax(Q, axis=2)
print(policy)