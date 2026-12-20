# The host target has no dialect: it lowers every pytorchsim op to plain loops, so it registers nothing with the build
# (dialects/src/targets.cmake) and this file only states that the directory is a target.
