# CPU checks

These tests execute no CUDA API. `executor_test.cpp` checks the production fixed
pool; `workspace_test.cpp` links the production workspace with mocked private
tensor fence/free operations and checks host bookkeeping only.

From an x64 MSVC developer prompt at the worktree root:

```bat
mkdir .s8_checks
cl /nologo /std:c++17 /EHsc /W4 /I cpp\include tools\registration_schedule_cpu\executor_test.cpp /Fe:.s8_checks\executor_test.exe /Fo:.s8_checks\executor_test.obj
.s8_checks\executor_test.exe
cl /nologo /std:c++17 /EHsc /W4 /I cpp\include /I "%CUDA_PATH%\include" tools\registration_schedule_cpu\workspace_test.cpp cpp\src\wbpp_measurement_workspace.cpp /Fe:.s8_checks\workspace_test.exe /Fo:.s8_checks\
.s8_checks\workspace_test.exe
```

Production CUDA fences, numerical equivalence and resource closure require the
root's exclusive GPU window and are explicitly pending.
