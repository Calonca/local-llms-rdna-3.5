/* The instructions of the graphics card that the kernels use, for the CPU (see cpu_rt.c) */
#define CV __attribute__((convergent))
typedef int   cpu_int4   __attribute__((ext_vector_type(4)));
typedef int   cpu_int8   __attribute__((ext_vector_type(8)));
typedef float cpu_float8 __attribute__((ext_vector_type(8)));
typedef half  cpu_half16 __attribute__((ext_vector_type(16)));

CV uint cpu_group_x(void);
CV uint cpu_group_y(void);
CV uint cpu_group_z(void);
CV uint cpu_item(void);
CV void cpu_barrier(void);
CV uint cpu_ballot(bool);
CV uint cpu_readfirstlane(uint);
CV uint cpu_readlane(uint, uint);
CV int  cpu_permlanex16(int, int, uint, uint, bool, bool);
CV int  cpu_dpp(int, int, uint, uint, uint, bool);
CV void cpu_wmma_i8(int, const cpu_int4 *, int, const cpu_int4 *, cpu_int8 *);
CV void cpu_wmma_f16(const cpu_half16 *, const cpu_half16 *, cpu_float8 *);

static inline cpu_int8 wmma_i8(int a_signed, cpu_int4 a, int b_signed, cpu_int4 b, cpu_int8 c, int clamp) {
    cpu_wmma_i8(a_signed, &a, b_signed, &b, &c);
    return c;
}
static inline cpu_float8 wmma_f16(cpu_half16 a, cpu_half16 b, cpu_float8 c) {
    cpu_wmma_f16(&a, &b, &c);
    return c;
}
static inline int sudot4(bool a_signed, uint a, bool b_signed, uint b, int c, bool clamp) {
    for (int i = 0; i < 32; i += 8)
        c += (a_signed ? (int)(char)(a >> i) : (int)(uchar)(a >> i)) * (b_signed ? (int)(char)(b >> i) : (int)(uchar)(b >> i));
    return c;
}

#define __builtin_amdgcn_workgroup_id_x cpu_group_x
#define __builtin_amdgcn_workgroup_id_y cpu_group_y
#define __builtin_amdgcn_workgroup_id_z cpu_group_z
#define __builtin_amdgcn_workitem_id_x cpu_item
#define __builtin_amdgcn_ballot_w32 cpu_ballot
#define __builtin_amdgcn_readfirstlane cpu_readfirstlane
#define __builtin_amdgcn_readlane cpu_readlane
#define __builtin_amdgcn_permlanex16 cpu_permlanex16
#define __builtin_amdgcn_update_dpp cpu_dpp
#define __builtin_amdgcn_sudot4 sudot4
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 wmma_i8
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 wmma_f16
