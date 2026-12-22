#src = #ttg.linear<{register=[[1], [2], [4], [32]], lane=[[0], [8], [16], [64], [128]], warp=[[256]], block=[]}>
#dst = #ttg.linear<{register=[[1], [128], [256], [32]], lane=[[2], [4], [0], [8], [16]], warp=[[64]], block=[]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  tt.func @convert_ldmatrix_broadcast_lane(%arg: tensor<512xf16, #src>) {
    %0 = ttg.convert_layout %arg : tensor<512xf16, #src> -> tensor<512xf16, #dst>
    tt.return
  }
}
