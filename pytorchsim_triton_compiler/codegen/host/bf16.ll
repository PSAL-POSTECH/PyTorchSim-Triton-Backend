; The f32 -> bf16 rounding (to nearest even, a NaN kept quiet) that opt makes of widen_lowp's integer narrowing and llc
; calls as __truncsfbf2 for a libgcc without it. Weak, so one that has it wins.
define weak bfloat @__truncsfbf2(float %x) {
  %bits = bitcast float %x to i32
  %high = lshr i32 %bits, 16
  %lsb = and i32 %high, 1
  %biased = add i32 %bits, 32767
  %up = add i32 %biased, %lsb
  %rne = lshr i32 %up, 16
  %nan = fcmp uno float %x, %x
  %quiet = or i32 %high, 64
  %pick = select i1 %nan, i32 %quiet, i32 %rne
  %half = trunc i32 %pick to i16
  %out = bitcast i16 %half to bfloat
  ret bfloat %out
}
