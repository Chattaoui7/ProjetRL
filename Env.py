class MazeEnv:
    """Maze environment for reinforcement learning.
    
    Attributes:
        maze: 2D numpy array where 1=wall, 0=path
        start: Starting position tuple (row, col)
        goal: Goal position tuple (row, col)
        n_rows: Number of rows in the maze
        n_cols: Number of columns in the maze
        state: Current agent position
    """
    
    def __init__(self, maze, start, goal):
        """Initialize the maze environment.
        
        Args:
            maze: 2D numpy array with wall/path values
            start: Starting position tuple (row, col)
            goal: Goal position tuple (row, col)
        """
        self.maze = maze
        self.start = start
        self.goal = goal
        self.n_rows, self.n_cols = maze.shape
        self.state = start

    def reset(self):
        """Reset environment to starting state.
        
        Returns:
            Current state (position tuple)
        """
        self.state = self.start
        return self.state

    def step(self, action):
        """Execute one step in the environment.
        
        Args:
            action: Integer 0=Up, 1=Down, 2=Left, 3=Right
            
        Returns:
            tuple: (new_state, reward, done)
        """
        row, col = self.state

        # 0=Up, 1=Down, 2=Left, 3=Right
        if action == 0:
            new_row, new_col = row - 1, col
        elif action == 1:
            new_row, new_col = row + 1, col
        elif action == 2:
            new_row, new_col = row, col - 1
        elif action == 3:
            new_row, new_col = row, col + 1

        # Vérifier limites + murs
        if (0 <= new_row < self.n_rows and
                0 <= new_col < self.n_cols and
                self.maze[new_row, new_col] == 0):
            self.state = (new_row, new_col)

        # Récompense
        if self.state == self.goal:
            return self.state, 10, True
        else:
            return self.state, -1, False