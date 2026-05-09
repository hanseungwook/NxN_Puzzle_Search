"""
Unit tests for npuzzle.py.

Covered modules and what each test class addresses:
- state_to_string, swap_cells, goal_test, get_successors: pure helpers
  with corner/edge/center hole positions and ordering contract.
- misplaced_heuristic, manhattan_heuristic: zero on goal, hole excluded,
  multi-tile displacement, the easy test case from __main__.
- bfs, dfs: success path on near-goal inputs, return-tuple shape, and
  the simulated solution actually reaching the goal.
- best_first, astar: success path, default-vs-custom heuristic
  (mock heuristic injected at the boundary), optimality where guaranteed.

Known gaps and ownership (intentionally NOT covered by passing tests;
tests in TestKnownLimitations are marked @skip with the rationale):

1. get_solution infinite-loops if the initial state already equals the
   goal — the loop predicate `parents.get(state) != initialState` never
   terminates when parents is empty. Owner: get_solution + each search
   wrapper. Fix: early-return [] when initial state is already the goal.

2. Search functions do not detect unsolvable inputs. They eventually
   return None after exploring all 181,440 reachable permutations, which
   is too slow to assert on in a unit test. Owner: bfs/dfs/best_first/
   astar entry points. Fix: parity / inversion check before searching.

3. best_first returns (None, 0, 0) on no-solution while bfs/dfs/astar
   return (None, states_expanded, max_frontier). Inconsistent contract.
   Owner: best_first.

4. get_successors, misplaced_heuristic, manhattan_heuristic hardcode
   `% 3`, `// 3`, `* 3`, `holeRow != 2`. Non-3x3 grids silently produce
   wrong results. Owner: those three functions.

5. Heap tie-breaking in best_first/astar falls back to comparing state
   tuples, so the specific action sequence returned for inputs with
   ties may shift across Python versions. Tests therefore assert
   solution length and that the simulated solution reaches the goal,
   not a specific action sequence — except for the trivially-unique
   one-step cases.
"""

import unittest
from io import StringIO
from contextlib import redirect_stdout

from npuzzle import (
    state_to_string,
    swap_cells,
    get_successors,
    goal_test,
    misplaced_heuristic,
    manhattan_heuristic,
    bfs,
    dfs,
    best_first,
    astar,
    print_result,
)


GOAL = ((0, 1, 2), (3, 4, 5), (6, 7, 8))


def _apply_solution(state, actions):
    """Replay an action sequence from a starting state and return the result."""
    current = state
    for action in actions:
        successors = dict(get_successors(current))
        if action not in successors:
            raise AssertionError(
                "action {!r} is not legal from state {!r}".format(action, current)
            )
        current = successors[action]
    return current


class TestStateToString(unittest.TestCase):
    def test_goal_state_format(self):
        self.assertEqual(state_to_string(GOAL), "0 1 2\n3 4 5\n6 7 8")

    def test_preserves_zero(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        self.assertIn("0", state_to_string(state))

    def test_single_row_state(self):
        self.assertEqual(state_to_string(((1, 2, 3),)), "1 2 3")

    def test_empty_state(self):
        self.assertEqual(state_to_string(()), "")


class TestSwapCells(unittest.TestCase):
    def test_swap_diagonal(self):
        state = ((1, 2, 3), (4, 5, 6), (7, 8, 0))
        self.assertEqual(
            swap_cells(state, 0, 0, 2, 2),
            ((0, 2, 3), (4, 5, 6), (7, 8, 1)),
        )

    def test_returns_tuple_of_tuples(self):
        result = swap_cells(((1, 2, 3), (4, 5, 6), (7, 8, 0)), 0, 0, 0, 1)
        self.assertIsInstance(result, tuple)
        for row in result:
            self.assertIsInstance(row, tuple)

    def test_does_not_mutate_input(self):
        state = ((1, 2, 3), (4, 5, 6), (7, 8, 0))
        swap_cells(state, 0, 0, 2, 2)
        self.assertEqual(state, ((1, 2, 3), (4, 5, 6), (7, 8, 0)))

    def test_self_swap_returns_equivalent_state(self):
        self.assertEqual(swap_cells(GOAL, 1, 1, 1, 1), GOAL)


class TestGoalTest(unittest.TestCase):
    def test_true_for_goal(self):
        self.assertTrue(goal_test(GOAL))

    def test_false_for_one_off_goal(self):
        self.assertFalse(goal_test(((1, 0, 2), (3, 4, 5), (6, 7, 8))))

    def test_false_for_reverse_state(self):
        self.assertFalse(goal_test(((8, 7, 6), (5, 4, 3), (2, 1, 0))))


class TestGetSuccessors(unittest.TestCase):
    """Action labels describe the direction the *tile* moves (not the hole).

    "Left"  → tile to the right of the hole moves left into the hole.
    "Right" → tile to the left of the hole moves right into the hole.
    "Up"    → tile below the hole moves up into the hole.
    "Down"  → tile above the hole moves down into the hole.
    """

    def test_hole_top_left_two_successors(self):
        # Hole at (0, 0). Only Left and Up are legal.
        successors = get_successors(GOAL)
        self.assertEqual([a for a, _ in successors], ["Left", "Up"])

    def test_hole_bottom_right_two_successors(self):
        state = ((1, 2, 3), (4, 5, 6), (7, 8, 0))
        successors = get_successors(state)
        self.assertEqual([a for a, _ in successors], ["Right", "Down"])

    def test_hole_center_four_successors(self):
        state = ((1, 2, 3), (4, 0, 5), (6, 7, 8))
        successors = get_successors(state)
        self.assertEqual(
            [a for a, _ in successors], ["Left", "Right", "Up", "Down"]
        )

    def test_hole_top_edge_three_successors(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        successors = get_successors(state)
        # Hole at (0, 1): Left, Right, Up legal; Down requires hole row > 0.
        self.assertEqual(
            [a for a, _ in successors], ["Left", "Right", "Up"]
        )

    def test_left_action_swaps_with_right_neighbor(self):
        successors = dict(get_successors(GOAL))
        self.assertEqual(successors["Left"], ((1, 0, 2), (3, 4, 5), (6, 7, 8)))

    def test_up_action_swaps_with_below_neighbor(self):
        successors = dict(get_successors(GOAL))
        self.assertEqual(successors["Up"], ((3, 1, 2), (0, 4, 5), (6, 7, 8)))

    def test_successor_states_are_tuples_of_tuples(self):
        for _, child in get_successors(GOAL):
            self.assertIsInstance(child, tuple)
            for row in child:
                self.assertIsInstance(row, tuple)


class TestMisplacedHeuristic(unittest.TestCase):
    def test_goal_returns_zero(self):
        self.assertEqual(misplaced_heuristic(GOAL), 0)

    def test_excludes_hole_from_count(self):
        # Tile 1 is at (0, 0) but belongs at (0, 1); hole shifted but ignored.
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        self.assertEqual(misplaced_heuristic(state), 1)

    def test_reverse_state_seven_misplaced(self):
        # Tile 4 lands on the center (1, 1) which is its goal; hole skipped.
        state = ((8, 7, 6), (5, 4, 3), (2, 1, 0))
        self.assertEqual(misplaced_heuristic(state), 7)

    def test_easy_main_case(self):
        # Matches the easy test_state in npuzzle.__main__.
        state = ((1, 4, 2), (0, 5, 8), (3, 6, 7))
        self.assertEqual(misplaced_heuristic(state), 7)


class TestManhattanHeuristic(unittest.TestCase):
    def test_goal_returns_zero(self):
        self.assertEqual(manhattan_heuristic(GOAL), 0)

    def test_excludes_hole(self):
        # Only tile 1 displaced by exactly one column.
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        self.assertEqual(manhattan_heuristic(state), 1)

    def test_two_tiles_each_one_step_off(self):
        state = ((1, 2, 0), (3, 4, 5), (6, 7, 8))
        # Tile 1: (0,0)→(0,1) = 1; tile 2: (0,1)→(0,2) = 1.
        self.assertEqual(manhattan_heuristic(state), 2)

    def test_easy_main_case(self):
        state = ((1, 4, 2), (0, 5, 8), (3, 6, 7))
        # Hand-calculated sum of per-tile Manhattan distances.
        self.assertEqual(manhattan_heuristic(state), 7)

    def test_lower_bound_on_optimal_path_length(self):
        # Manhattan is admissible, so it never exceeds the optimal solution
        # length. Verify against BFS on a small input.
        state = ((3, 1, 2), (6, 4, 5), (0, 7, 8))
        bfs_solution, _, _ = bfs(state)
        self.assertLessEqual(manhattan_heuristic(state), len(bfs_solution))


class TestBFS(unittest.TestCase):
    def test_one_step_solution(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, expanded, frontier = bfs(state)
        self.assertEqual(solution, ["Right"])
        self.assertGreaterEqual(expanded, 1)
        self.assertGreaterEqual(frontier, 0)

    def test_two_step_solution_optimal_length(self):
        state = ((3, 1, 2), (6, 4, 5), (0, 7, 8))
        solution, _, _ = bfs(state)
        self.assertEqual(len(solution), 2)
        self.assertEqual(_apply_solution(state, solution), GOAL)

    def test_returns_three_values(self):
        result = bfs(((1, 0, 2), (3, 4, 5), (6, 7, 8)))
        self.assertEqual(len(result), 3)

    def test_easy_main_case_solution_reaches_goal(self):
        state = ((1, 4, 2), (0, 5, 8), (3, 6, 7))
        solution, _, _ = bfs(state)
        self.assertIsNotNone(solution)
        self.assertEqual(_apply_solution(state, solution), GOAL)


class TestDFS(unittest.TestCase):
    def test_one_step_input_finds_a_solution(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, _, _ = dfs(state)
        self.assertIsNotNone(solution)
        self.assertEqual(_apply_solution(state, solution), GOAL)

    def test_returns_three_values(self):
        result = dfs(((1, 0, 2), (3, 4, 5), (6, 7, 8)))
        self.assertEqual(len(result), 3)

    def test_two_step_input_finds_a_valid_solution(self):
        # DFS does not guarantee optimality; only assert validity.
        state = ((3, 1, 2), (6, 4, 5), (0, 7, 8))
        solution, _, _ = dfs(state)
        self.assertIsNotNone(solution)
        self.assertEqual(_apply_solution(state, solution), GOAL)


class TestBestFirst(unittest.TestCase):
    def test_one_step_solution_default_heuristic(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, _, _ = best_first(state)
        self.assertEqual(solution, ["Right"])

    def test_returns_three_values(self):
        result = best_first(((1, 0, 2), (3, 4, 5), (6, 7, 8)))
        self.assertEqual(len(result), 3)

    def test_custom_heuristic_is_invoked(self):
        # Boundary mock: replace the heuristic function and confirm it is
        # consulted while still producing a correct solution.
        seen_states = []

        def spy_heuristic(state):
            seen_states.append(state)
            return manhattan_heuristic(state)

        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, _, _ = best_first(state, spy_heuristic)
        self.assertEqual(solution, ["Right"])
        self.assertGreater(len(seen_states), 0)

    def test_with_misplaced_heuristic_solves_easy_case(self):
        state = ((1, 4, 2), (0, 5, 8), (3, 6, 7))
        solution, _, _ = best_first(state, misplaced_heuristic)
        self.assertIsNotNone(solution)
        self.assertEqual(_apply_solution(state, solution), GOAL)


class TestAStar(unittest.TestCase):
    def test_one_step_solution_default_heuristic(self):
        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, _, _ = astar(state)
        self.assertEqual(solution, ["Right"])

    def test_two_step_optimal_with_manhattan(self):
        state = ((3, 1, 2), (6, 4, 5), (0, 7, 8))
        solution, _, _ = astar(state, manhattan_heuristic)
        self.assertEqual(len(solution), 2)
        self.assertEqual(_apply_solution(state, solution), GOAL)

    def test_returns_three_values(self):
        result = astar(((1, 0, 2), (3, 4, 5), (6, 7, 8)), manhattan_heuristic)
        self.assertEqual(len(result), 3)

    def test_custom_heuristic_is_invoked(self):
        seen_states = []

        def spy_heuristic(state):
            seen_states.append(state)
            return manhattan_heuristic(state)

        state = ((1, 0, 2), (3, 4, 5), (6, 7, 8))
        solution, _, _ = astar(state, spy_heuristic)
        self.assertEqual(solution, ["Right"])
        self.assertGreater(len(seen_states), 0)

    def test_zero_heuristic_still_produces_optimal_solution(self):
        # A zero heuristic reduces A* to uniform-cost search. Optimal length
        # should match BFS's.
        state = ((3, 1, 2), (6, 4, 5), (0, 7, 8))
        bfs_solution, _, _ = bfs(state)
        astar_solution, _, _ = astar(state, lambda s: 0)
        self.assertEqual(len(astar_solution), len(bfs_solution))
        self.assertEqual(_apply_solution(state, astar_solution), GOAL)

    def test_optimal_length_matches_bfs_on_easy_case(self):
        state = ((1, 4, 2), (0, 5, 8), (3, 6, 7))
        bfs_solution, _, _ = bfs(state)
        astar_solution, _, _ = astar(state, manhattan_heuristic)
        self.assertEqual(len(bfs_solution), len(astar_solution))
        self.assertEqual(_apply_solution(state, astar_solution), GOAL)


class TestPrintResult(unittest.TestCase):
    def test_with_solution_prints_action_count(self):
        buf = StringIO()
        with redirect_stdout(buf):
            print_result(["Up", "Down"], 5, 3)
        output = buf.getvalue()
        self.assertIn("2 actions", output)
        self.assertIn("5", output)
        self.assertIn("3", output)

    def test_no_solution_prints_no_solution_message(self):
        buf = StringIO()
        with redirect_stdout(buf):
            print_result(None, 0, 0)
        self.assertIn("No solution", buf.getvalue())


class TestKnownLimitations(unittest.TestCase):
    """These tests document bugs/limitations and are intentionally skipped.

    Removing the @skip marker should reveal the failing behavior described.
    """

    @unittest.skip(
        "get_solution loops forever when the initial state == goal; needs "
        "early-return in bfs/dfs/best_first/astar. See module docstring #1."
    )
    def test_bfs_handles_initial_state_at_goal(self):
        solution, _, _ = bfs(GOAL)
        self.assertEqual(solution, [])

    @unittest.skip(
        "Searches do not parity-check unsolvable inputs and would expand all "
        "181,440 reachable states before returning None. See module docstring #2."
    )
    def test_unsolvable_input_returns_none_quickly(self):
        # Classic unsolvable 8-puzzle (odd number of inversions).
        unsolvable = ((1, 2, 3), (4, 5, 6), (8, 7, 0))
        solution, _, _ = bfs(unsolvable)
        self.assertIsNone(solution)

    @unittest.skip(
        "best_first returns (None, 0, 0) on no-solution while bfs/dfs/astar "
        "return (None, states_expanded, max_frontier). See module docstring #3."
    )
    def test_best_first_no_solution_shape_consistent_with_other_searches(self):
        unsolvable = ((1, 2, 3), (4, 5, 6), (8, 7, 0))
        bf = best_first(unsolvable)
        bs = bfs(unsolvable)
        # On no-solution, all four searches should report the same kind of
        # exploration counters.
        self.assertEqual(bool(bf[1]), bool(bs[1]))

    @unittest.skip(
        "Heuristics and successor generation hardcode the 3x3 grid. "
        "See module docstring #4."
    )
    def test_4x4_puzzle_supported(self):
        state = (
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (8, 9, 10, 11),
            (12, 13, 14, 15),
        )
        self.assertEqual(misplaced_heuristic(state), 0)


if __name__ == "__main__":
    unittest.main()
