add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
add_executable(weave_model tests/weave_model.cpp)  # the interleave's decisions (weave.h), model checked
add_executable(k3_plan tests/k3_plan.cpp)
add_executable(kv_blocks tests/kv_blocks.cpp)
add_executable(memwatch_test tests/memwatch_test.cpp)  # the memory watch's decisions (memwatch.h)
