module CheckShutdown

import MPI, PetscWrap, SlepcWrap

# Register before the first solve so this runs after the solver's exit hooks
# on each rank. A Julia exception in an atexit hook alone does not fail CI.
atexit() do code
    iszero(code) || return
    try
        petsc, slepc = Ref{Cint}(0), Ref{Cint}(0)
        @assert iszero(ccall((:PetscFinalized, PetscWrap.libpetsc), Cint, (Ref{Cint},), petsc))
        @assert iszero(ccall((:SlepcFinalized, SlepcWrap.libslepc), Cint, (Ref{Cint},), slepc))
        @assert !iszero(slepc[]) "SLEPc is still active"
        @assert !iszero(petsc[]) "PETSc is still active"
        @assert MPI.Finalized() "MPI is still active"
    catch err
        @error "Incomplete solver shutdown" exception=(err, catch_backtrace())
        exit(1)
    end
end

end
