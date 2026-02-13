
import math
import copy
import time
from abc import ABC, abstractmethod

# =============================================================================
# 1. ABSTRACT GAME INTERFACE
# =============================================================================

class Game(ABC):
    @abstractmethod
    def get_initial_state(self):
        """Return the initial game state."""
        pass

    @abstractmethod
    def get_current_player(self, state):
        """Return the current player (1 for MAX, -1 for MIN)."""
        pass

    @abstractmethod
    def get_legal_actions(self, state):
        """Return a list of legal actions from the given state."""
        pass

    @abstractmethod
    def apply_action(self, state, action):
        """Apply an action to the state and return the new state."""
        pass

    @abstractmethod
    def is_terminal(self, state):
        """Return True if the state is a terminal (game over) state."""
        pass

    @abstractmethod
    def evaluate(self, state):
        """
        Return the utility/heuristic value of the state.
        Positive values favor MAX player, negative values favor MIN player.
        """
        pass

    @abstractmethod
    def display(self, state):
        """Display the current game state."""
        pass


# =============================================================================
# 2. MINIMAX ALGORITHM WITH ALPHA-BETA PRUNING
# =============================================================================

class MinimaxAgent:

    def __init__(self, game, max_depth=None):
        self.game = game
        self.max_depth = max_depth
        self.nodes_explored = 0

    def get_best_action(self, state):
        
        self.nodes_explored = 0
        player = self.game.get_current_player(state)

        best_action = None

        if player == 1:  # MAX player
            best_value = -math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                value = self._minimax(new_state, 1, -math.inf, math.inf, False)
                if value > best_value:
                    best_value = value
                    best_action = action
        else:  # MIN player
            best_value = math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                value = self._minimax(new_state, 1, -math.inf, math.inf, True)
                if value < best_value:
                    best_value = value
                    best_action = action

        return best_action

    def _minimax(self, state, depth, alpha, beta, is_maximizing):
        
        self.nodes_explored += 1

        # Base case: terminal state or depth limit reached
        if self.game.is_terminal(state):
            return self.game.evaluate(state)
        if self.max_depth is not None and depth >= self.max_depth:
            return self.game.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                eval_score = self._minimax(new_state, depth + 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Beta cutoff (prune)
            return max_eval
        else:
            min_eval = math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                eval_score = self._minimax(new_state, depth + 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # Alpha cutoff (prune)
            return min_eval


# =============================================================================
# 3. MINIMAX WITHOUT ALPHA-BETA PRUNING (for comparison)
# =============================================================================

class MinimaxAgentNoPruning:
    
    def __init__(self, game, max_depth=None):
        self.game = game
        self.max_depth = max_depth
        self.nodes_explored = 0

    def get_best_action(self, state):
        """Determine the best action using plain Minimax."""
        self.nodes_explored = 0
        player = self.game.get_current_player(state)

        best_action = None

        if player == 1:  # MAX player
            best_value = -math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                value = self._minimax(new_state, 1, False)
                if value > best_value:
                    best_value = value
                    best_action = action
        else:  # MIN player
            best_value = math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                value = self._minimax(new_state, 1, True)
                if value < best_value:
                    best_value = value
                    best_action = action

        return best_action

    def _minimax(self, state, depth, is_maximizing):
        """Plain Minimax recursive search (no pruning)."""
        self.nodes_explored += 1

        if self.game.is_terminal(state):
            return self.game.evaluate(state)
        if self.max_depth is not None and depth >= self.max_depth:
            return self.game.evaluate(state)

        if is_maximizing:
            max_eval = -math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                eval_score = self._minimax(new_state, depth + 1, False)
                max_eval = max(max_eval, eval_score)
            return max_eval
        else:
            min_eval = math.inf
            for action in self.game.get_legal_actions(state):
                new_state = self.game.apply_action(state, action)
                eval_score = self._minimax(new_state, depth + 1, True)
                min_eval = min(min_eval, eval_score)
            return min_eval


# =============================================================================
# 4. TIC-TAC-TOE GAME IMPLEMENTATION
# =============================================================================

class TicTacToe(Game):
  
    SYMBOLS = {0: " ", 1: "X", -1: "O"}

    def get_initial_state(self):
        return {
            "board": [[0, 0, 0],
                      [0, 0, 0],
                      [0, 0, 0]],
            "current_player": 1  # X goes first (MAX player)
        }

    def get_current_player(self, state):
        return state["current_player"]

    def get_legal_actions(self, state):
        actions = []
        for r in range(3):
            for c in range(3):
                if state["board"][r][c] == 0:
                    actions.append((r, c))
        return actions

    def apply_action(self, state, action):
        r, c = action
        new_state = copy.deepcopy(state)
        new_state["board"][r][c] = state["current_player"]
        new_state["current_player"] = -state["current_player"]
        return new_state

    def is_terminal(self, state):
        return self._check_winner(state) is not None or len(self.get_legal_actions(state)) == 0

    def evaluate(self, state):
        """
        Returns:
            +10 if X (MAX) wins
            -10 if O (MIN) wins
              0 for a draw or non-terminal state
        """
        winner = self._check_winner(state)
        if winner == 1:
            return 10
        elif winner == -1:
            return -10
        else:
            return 0

    def _check_winner(self, state):
        """Check if there is a winner. Returns 1, -1, or None."""
        board = state["board"]

        # Check rows
        for r in range(3):
            if board[r][0] == board[r][1] == board[r][2] != 0:
                return board[r][0]

        # Check columns
        for c in range(3):
            if board[0][c] == board[1][c] == board[2][c] != 0:
                return board[0][c]

        # Check diagonals
        if board[0][0] == board[1][1] == board[2][2] != 0:
            return board[0][0]
        if board[0][2] == board[1][1] == board[2][0] != 0:
            return board[0][2]

        return None

    def display(self, state):
        board = state["board"]
        print()
        print("     0   1   2")
        print("   +---+---+---+")
        for r in range(3):
            row_str = f" {r} |"
            for c in range(3):
                row_str += f" {self.SYMBOLS[board[r][c]]} |"
            print(row_str)
            print("   +---+---+---+")
        print()


# =============================================================================
# 5. GAME MODES
# =============================================================================

def play_human_vs_ai():
    """Interactive mode: Human plays against the Minimax AI."""
    game = TicTacToe()
    agent = MinimaxAgent(game)
    state = game.get_initial_state()

    print("=" * 45)
    print("   TIC-TAC-TOE: Human (X) vs AI (O)")
    print("=" * 45)
    print("Enter moves as: row col  (e.g., '1 2')")
    print("Positions are 0-indexed (0, 1, or 2).")

    game.display(state)

    while not game.is_terminal(state):
        if game.get_current_player(state) == 1:
            # Human's turn (X, MAX)
            print("Your turn (X):")
            while True:
                try:
                    move = input("  Enter row col: ").strip().split()
                    r, c = int(move[0]), int(move[1])
                    if (r, c) in game.get_legal_actions(state):
                        break
                    else:
                        print("  Invalid move. Try again.")
                except (ValueError, IndexError):
                    print("  Invalid input. Enter two numbers (e.g., '1 2').")

            state = game.apply_action(state, (r, c))
        else:
            # AI's turn (O, MIN)
            print("AI is thinking...")
            start = time.time()
            action = agent.get_best_action(state)
            elapsed = time.time() - start
            print(f"  AI plays: {action[0]} {action[1]}  "
                  f"(explored {agent.nodes_explored} nodes in {elapsed:.3f}s)")
            state = game.apply_action(state, action)

        game.display(state)

    # Game over
    winner = game._check_winner(state)
    print("=" * 45)
    if winner == 1:
        print("  Result: X wins! (You beat the AI!)")
    elif winner == -1:
        print("  Result: O wins! (AI wins!)")
    else:
        print("  Result: It's a draw!")
    print("=" * 45)


def play_ai_vs_ai():
    """Demonstration mode: Two Minimax agents play against each other."""
    game = TicTacToe()
    agent_x = MinimaxAgent(game)  # MAX player with alpha-beta
    agent_o = MinimaxAgent(game)  # MIN player with alpha-beta
    state = game.get_initial_state()

    print("=" * 45)
    print("   TIC-TAC-TOE: AI (X) vs AI (O)")
    print("   Both using Minimax + Alpha-Beta Pruning")
    print("=" * 45)

    game.display(state)
    move_num = 1

    while not game.is_terminal(state):
        current = game.get_current_player(state)
        agent = agent_x if current == 1 else agent_o
        label = "X (MAX)" if current == 1 else "O (MIN)"

        start = time.time()
        action = agent.get_best_action(state)
        elapsed = time.time() - start

        print(f"Move {move_num} - {label} plays: {action[0]} {action[1]}  "
              f"(explored {agent.nodes_explored} nodes in {elapsed:.4f}s)")

        state = game.apply_action(state, action)
        game.display(state)
        move_num += 1

    # Game over
    winner = game._check_winner(state)
    print("=" * 45)
    if winner == 1:
        print("  Result: X (MAX) wins!")
    elif winner == -1:
        print("  Result: O (MIN) wins!")
    else:
        print("  Result: Draw! (expected with optimal play)")
    print("=" * 45)


def compare_pruning():
    """Compare Minimax with and without Alpha-Beta Pruning."""
    game = TicTacToe()
    state = game.get_initial_state()

    print("=" * 55)
    print("   COMPARISON: Minimax vs Minimax + Alpha-Beta Pruning")
    print("=" * 55)
    print()

    # Without pruning
    agent_no_prune = MinimaxAgentNoPruning(game)
    start = time.time()
    action1 = agent_no_prune.get_best_action(state)
    time_no_prune = time.time() - start

    # With pruning
    agent_prune = MinimaxAgent(game)
    start = time.time()
    action2 = agent_prune.get_best_action(state)
    time_prune = time.time() - start

    print(f"  Plain Minimax:")
    print(f"    Best action : {action1}")
    print(f"    Nodes explored: {agent_no_prune.nodes_explored}")
    print(f"    Time          : {time_no_prune:.4f}s")
    print()
    print(f"  Minimax + Alpha-Beta Pruning:")
    print(f"    Best action : {action2}")
    print(f"    Nodes explored: {agent_prune.nodes_explored}")
    print(f"    Time          : {time_prune:.4f}s")
    print()

    if agent_no_prune.nodes_explored > 0:
        reduction = (1 - agent_prune.nodes_explored / agent_no_prune.nodes_explored) * 100
        print(f"  Alpha-Beta pruned {reduction:.1f}% of the search space!")
    print("=" * 55)


# =============================================================================
# 6. MAIN MENU
# =============================================================================

def main():
    print()
    print("╔═══════════════════════════════════════════════╗")
    print("║     MINIMAX GAME-PLAYING AGENT SOLUTION       ║")
    print("║     Tic-Tac-Toe with Alpha-Beta Pruning       ║")
    print("╚═══════════════════════════════════════════════╝")
    print()

    while True:
        print("Select a mode:")
        print("  1. Human vs AI")
        print("  2. AI vs AI (demonstration)")
        print("  3. Compare: Minimax vs Alpha-Beta Pruning")
        print("  4. Exit")
        print()

        choice = input("Enter choice (1-4): ").strip()

        if choice == "1":
            play_human_vs_ai()
        elif choice == "2":
            play_ai_vs_ai()
        elif choice == "3":
            compare_pruning()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")
        print()


if __name__ == "__main__":
    main()
