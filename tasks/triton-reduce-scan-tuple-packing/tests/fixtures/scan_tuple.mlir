#tuple = #ttg.linear<{register = [[8, 0], [16, 0], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4]], warp = [[4, 0], [0, 0]], block = []}>
!word = tensor<128x8xi32, #tuple>
!wide = tensor<128x8xi64, #tuple>
#columns = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1]}>
!t = tensor<4x32xi16, #columns>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @test_scan_tuple_reverse(%a: !word, %b: !wide, %c: !word) -> (!word, !wide, !word) {
    %result:3 = "tt.scan"(%a, %b, %c) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a1: i32, %b1: i64, %c1: i32, %a2: i32, %b2: i64, %c2: i32):
      %a12 = arith.muli %a1, %a2 : i32
      %a2_wide = arith.extsi %a2 : i32 to i64
      %b12 = arith.muli %b1, %a2_wide : i64
      %b_sum = arith.addi %b12, %b2 : i64
      %c_sum = arith.addi %c1, %c2 : i32
      tt.scan.return %a12, %b_sum, %c_sum : i32, i64, i32
    }) : (!word, !wide, !word) -> (!word, !wide, !word)
    tt.return %result#0, %result#1, %result#2 : !word, !wide, !word
  }

  tt.func private @test_scan_packed_bank(%x: !t, %y: !t) -> (!t, !t) {
    %result:2 = "tt.scan"(%x, %y) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%x0: i16, %y0: i16, %x1: i16, %y1: i16):
      %a = arith.addi %x0, %x1 : i16
      %b = arith.addi %y0, %y1 : i16
      tt.scan.return %a, %b : i16, i16
    }) : (!t, !t) -> (!t, !t)
    tt.return %result#0, %result#1 : !t, !t
  }
}
