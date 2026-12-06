idf_component_register(
    SRCS "src/neurolora.c"
    INCLUDE_DIRS "include"
)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -funroll-loops)
