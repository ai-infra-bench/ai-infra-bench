// Hidden verification tests using only public LinearLayout / swizzling APIs.
TEST_F(SwizzleTest, HiddenGroupedScanRecords) {
  auto check = [&](int lanes, int banks, int bits, LocalMemOpTile loadTile) {
    std::vector<std::vector<int32_t>> lane = {
        {1, 0}, {2, 0}, {0, 4}, {4, 0}, {8, 0}};
    if (lanes == 64)
      lane.push_back({16, 0});
    auto access = [&] {
      return LinearLayout({{S("register"), {}},
                           {S("lane"), lane},
                           {S("warp"), {}},
                           {S("block"), {}}},
                          {{S("column"), lanes / 2}, {S("segment"), 128}},
                          /*requireSurjective=*/false);
    };
    auto src = access();
    lane[2] = {0, 0};
    auto dst = access();
    auto shared = optimalSwizzlingLdSt(src, dst, bits, banks, {}, loadTile);
    EXPECT_EQ(shared.getInDimSize(S("vector")), 1);
    EXPECT_EQ(shared.getInDimSize(S("reps")), 1);
    EXPECT_EQ(shared.getTotalInDimSize(), src.getTotalOutDimSize());
    auto [r, w] =
        bankConflictsLdSt(src, dst, shared, bits, banks, {}, loadTile);
    EXPECT_EQ(r, 0);
    EXPECT_EQ(w, 0);
  };
  for (int bits : {8, 16, 32, 64, 128})
    check(32, 32, bits, {});
  check(64, 32, 128, {{}, {}, {1, 2, 20}});
  check(64, 64, 128, {{}, {}, {1, 2, 12, 20}});
}

TEST_F(SwizzleTest, HiddenSubwordAccessPreservesLogicalOrder) {
  LinearLayout lanes({{S("register"), {}},
                      {S("lane"), {{1}, {2}, {4}, {8}, {16}}},
                      {S("warp"), {}},
                      {S("block"), {}}},
                     {{S("dim0"), 4096}}, /*requireSurjective=*/false);
  auto smem = optimalSwizzlingLdSt(lanes, lanes, 16);
  EXPECT_EQ(smem.flattenIns(),
            LinearLayout::identity1D(4096, S("vector"), S("dim0")));
}

TEST_F(SwizzleTest, HiddenAsymmetricVectorizationTakesPriorityOverLogicalOrder) {
  LinearLayout src({{S("register"), {}},
                    {S("lane"), {{0}, {1}, {2}, {4}, {8}}},
                    {S("warp"), {{16}, {32}}},
                    {S("block"), {}}},
                   {S("dim0")});
  LinearLayout dst({{S("register"), {{32}}},
                    {S("lane"), {{0}, {1}, {2}, {4}, {8}}},
                    {S("warp"), {{16}, {0}}},
                    {S("block"), {}}},
                   {S("dim0")});
  auto smem = optimalSwizzlingLdSt(src, dst, 32);
  EXPECT_EQ(smem.getBasis(S("bank"), 0, S("dim0")), 32);
}

TEST_F(SwizzleTest, HiddenRepeatedWarpSwapped32Bank) {
  LinearLayout src(
      {{S("register"), {{1}, {2}, {4}, {8}}},
       {S("lane"), {{16}, {32}, {64}, {128}, {256}, {512}}},
       {S("warp"), {}},
       {S("block"), {}}},
      {S("dim0")});
  LinearLayout dst(
      {{S("register"), {{1}, {2}, {4}, {8}}},
       {S("lane"), {{16}, {32}, {128}, {64}, {256}, {512}}},
       {S("warp"), {}},
       {S("block"), {}}},
      {S("dim0")});
  auto smem = optimalSwizzlingLdSt(src, dst, /*bitwidth=*/32,
                                   /*numBanks=*/32, /*srcTile=*/{},
                                   /*dstTile=*/{{}, {}, {1, 2, 20}});
  auto [r, w] = bankConflictsLdSt(src, dst, smem, /*bitwidth=*/32,
                                  /*numBanks=*/32, /*srcTile=*/{},
                                  /*dstTile=*/{{}, {}, {1, 2, 20}});
  EXPECT_EQ(r, 0);
  EXPECT_EQ(w, 0);

  auto ctas = LinearLayout::identity1D(2, S("block"), S("dim0"));
  auto regs = LinearLayout::identity1D(2, S("register"), S("dim0"));
  auto reps = LinearLayout::identity1D(2, S("reps"), S("dim0"));
  auto repeated = optimalSwizzlingLdSt(src * ctas * regs, dst * ctas * regs, 32,
                                       32, {}, {{}, {}, {1, 2, 20}});
  EXPECT_EQ(repeated, smem * ctas * reps);
}
