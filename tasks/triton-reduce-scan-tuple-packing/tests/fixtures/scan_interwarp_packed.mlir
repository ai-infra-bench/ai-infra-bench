#columns = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1]}>
#pairs = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
!values = tensor<64x64xf32, #pairs>
!keys = tensor<64x64xi64, #pairs>
!counts = tensor<64x64xi32, #pairs>
!single = tensor<64x32xi64, #columns>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {
  tt.func private @test_scan_interwarp_packed(%values: !values, %keys: !keys, %counts: !counts) -> (!values, !keys, !counts) {
    %result:3 = "tt.scan"(%values, %keys, %counts) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %ka: i64, %na: i32, %b: f32, %kb: i64, %nb: i32):
      %same = arith.cmpi eq, %ka, %kb : i64
      %sum = arith.addf %a, %b : f32
      %value = arith.select %same, %sum, %b : f32
      %count = arith.addi %na, %nb : i32
      tt.scan.return %value, %kb, %count : f32, i64, i32
    }) : (!values, !keys, !counts) -> (!values, !keys, !counts)
    tt.return %result#0, %result#1, %result#2 : !values, !keys, !counts
  }

  tt.func private @test_scan_interwarp_single_column(%a: !single, %b: !single) -> (!single, !single) {
    %result:2 = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i64, %b1: i64, %a2: i64, %b2: i64):
      %a_sum = arith.addi %a1, %a2 : i64
      %b_sum = arith.addi %b1, %b2 : i64
      tt.scan.return %a_sum, %b_sum : i64, i64
    }) : (!single, !single) -> (!single, !single)
    tt.return %result#0, %result#1 : !single, !single
  }
}
