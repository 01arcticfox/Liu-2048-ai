// Formation-rule oracle: prints what the native engine scores at a fixed depth,
// so the WebAssembly port can be checked against it board by board.
//
// stdin: one board per line, 16 tile values (0 = empty, otherwise a power of two)
//        followed by the depth. Lines starting with '#' are ignored.
// usage: fmtcheck [--nointact]
//
// Output per board: one line per direction with the direction index the solver
// uses, the score, and the board that direction leads to (as 16 ranks), which is
// how the caller matches directions across the two engines without having to
// trust either one's numbering.

#include "../src/solver/Solver4x4.h"

#include <cstdio>
#include <iostream>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  bool ignoreFormation = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--nointact") == 0) ignoreFormation = true;

  // The solver carries 65k-entry line tables and a 4 MB transposition table, so
  // it belongs on the heap: on the stack it overruns the default 1 MB.
  std::unique_ptr<Solver4x4> solver(new Solver4x4());
  solver->setIgnoreFormation(ignoreFormation);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<int> vals;
    int depth = 5;
    {
      const char* p = line.c_str();
      char* end = nullptr;
      for (;;) {
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        vals.push_back((int)v);
        p = end;
      }
    }

    if (vals.size() < 17) continue;
    depth = vals[16];
    Solver4x4::BoardMatrix board(4, std::vector<int>(4, 0));
    for (int i = 0; i < 16; ++i) board[i / 4][i % 4] = vals[i];

    const std::vector<Solver4x4::MoveScore> scores = solver->scoreAllAtDepth(board, depth);
    std::vector<Solver4x4::BoardMatrix> after = solver->debugMoveBoards(board);
    for (std::size_t i = 0; i < scores.size() && i < after.size(); ++i) {
      std::printf("B %d %.6f %d", scores[i].dir, scores[i].score, scores[i].allowed ? 1 : 0);
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
          int v = after[i][r][c];
          int rank = 0;
          while (v > 1) { v >>= 1; rank += 1; }
          std::printf(" %d", rank);
        }
      std::printf("\n");
    }
    std::printf("E\n");
    std::fflush(stdout);
  }
  return 0;
}
