# Solve the cases in cases.json with GXBeam and write reference.json.
#   julia --project=tests/gxbeam tests/gxbeam/run.jl
using GXBeam, StaticArrays, LinearAlgebra, SparseArrays, JSON, ForwardDiff

mat(a) = permutedims(reduce(hcat, [Float64.(r) for r in a]))
vec3(a) = SVector{3,Float64}(a)

# Rotation matrix of a Wiener-Milenkovic parameter vector.
function rotation(c)
    c0 = 2 - (c' * c) / 8
    ct = @SMatrix [0 -c[3] c[2]; c[3] 0 -c[1]; -c[2] c[1] 0]
    ((c0^2 - c' * c) * I + 2 * c * c' + 2 * c0 * ct) / (4 - c0)^2
end

function newton!(sys, asm; prescribed_conditions, point_masses, distributed_loads, gravity, angular_velocity, xpfunc)
    z = @SVector zeros(3)
    constants = (; assembly=asm, indices=sys.indices, structural_damping=false, two_dimensional=false,
        force_scaling=sys.force_scaling, xpfunc, pfunc=(p, t) -> (;), t=0.0, prescribed_conditions,
        distributed_loads, point_masses, gravity, linear_velocity=z, angular_velocity,
        linear_acceleration=z, angular_acceleration=z)
    x = zeros(length(sys.x))
    r = similar(x)
    J = zeros(length(x), length(x))
    residual!(r, x) = GXBeam.steady_residual!(r, x, nothing, constants)
    for it in 1:50
        residual!(r, x)
        ForwardDiff.jacobian!(J, residual!, similar(x), x)
        dx = -(J \ r)
        x .+= dx
        if norm(dx) < 1e-10 * max(norm(x), 1e-6)
            sys.x .= x
            M = spzeros(length(x), length(x))
            GXBeam.mass_matrix!(M, x, nothing, constants)
            return J, Matrix(M)
        end
    end
    error("Newton iteration did not converge")
end

function solve(c)
    pts = [vec3(p) for p in c["points"]]
    start, stop = Int.(c["start"]) .+ 1, Int.(c["stop"]) .+ 1
    asm = Assembly(pts, start, stop;
        frames=[SMatrix{3,3}(mat(f)) for f in c["frames"]],
        compliance=[SMatrix{6,6}(mat(s)) for s in c["compliance"]],
        mass=[SMatrix{6,6}(mat(m)) for m in c["mass"]])
    fixed = [Bool.(f) for f in c["fixed"]]
    load = [Float64.(f) for f in c["node_force"]]
    springs = [(Int(s["node"]) + 1, mat(s["K"])) for s in c["springs"]]
    arms = [(Int(a["node"]) + 1, vec3(a["offset"]), vec3(a["force"])) for a in c["arms"]]
    sys = DynamicSystem(asm)
    icol = sys.indices.icol_point

    function condition(i, F)
        k = (:ux, :uy, :uz, :theta_x, :theta_y, :theta_z)
        l = (:Fx, :Fy, :Fz, :Mx, :My, :Mz)
        PrescribedConditions(; (fixed[i][j] ? k[j] => 0.0 : l[j] => F[j] for j in 1:6)...)
    end
    special = Set(vcat([s[1] for s in springs], [a[1] for a in arms]))
    active = [i for i in eachindex(pts) if any(fixed[i]) || any(!iszero, load[i]) || i in special]
    base = Dict(i => condition(i, load[i]) for i in active)
    function with_state(x, p, t)
        pc = Dict{Int,PrescribedConditions{eltype(x)}}()
        for i in active
            F = Vector{eltype(x)}(load[i])
            if i in special
                q = [fixed[i][j] ? zero(eltype(x)) : x[icol[i]+j-1] for j in 1:6]
                th = SVector{3}(q[4], q[5], q[6])
                for (n, K) in springs; n == i && (F -= K * q); end
                for (n, off, f) in arms; n == i && (F += vcat(f, cross(rotation(th) * off, f))); end
            end
            pc[i] = condition(i, F)
        end
        (; prescribed_conditions=pc)
    end
    masses = Dict(Int(m["node"]) + 1 => PointMass(SMatrix{6,6}(mat(m["M"]))) for m in c["masses"])
    loads = Dict(Int(d["elem"]) + 1 => DistributedLoads(asm, Int(d["elem"]) + 1;
        s1=0.0, s2=norm(pts[stop[Int(d["elem"])+1]] - pts[start[Int(d["elem"])+1]]),
        fx=s -> d["w"][1], fy=s -> d["w"][2], fz=s -> d["w"][3]) for d in c["dist"])
    kw = (; prescribed_conditions=base, point_masses=masses, distributed_loads=loads,
        gravity=vec3(c["gravity"]), angular_velocity=vec3(c["omega"]))
    isempty(special) || (kw = (; kw..., xpfunc=with_state))

    out = Dict{String,Any}()
    if isempty(special)
        sys, state, ok = steady_state_analysis!(sys, asm; kw...)
        ok || error("steady state did not converge")
    else
        # GXBeam preconditions state-dependent loads without the springs, which is singular
        # for a floating body, so apply Newton's method to its residual here.
        K, M = newton!(sys, asm; kw...)
    end
    pcs = isempty(special) ? base : with_state(sys.x, nothing, 0.0).prescribed_conditions
    st = AssemblyState(sys, asm; prescribed_conditions=pcs)
    out["disp"] = [vcat(p.u, p.theta) for p in st.points]
    out["load"] = [vcat(p.F, p.M) for p in st.points]
    if c["nev"] > 0
        if isempty(special)
            sys, lam, V, ok = eigenvalue_analysis!(sys, asm; kw..., nev=Int(c["nev"]))
            ok || error("eigenvalue steady state did not converge")
        else  # GXBeam's own route builds an empty stiffness matrix for state-dependent loads
            mu, V = eigen(K \ M)
            order = sortperm(abs.(mu); rev=true)[1:Int(c["nev"])]
            lam, V = -1 ./ mu[order], V[:, order]
        end
        keep = [i for i in eachindex(lam) if imag(lam[i]) > 0]
        keep = keep[sortperm(imag.(lam[keep]))]
        out["freq"] = imag.(lam[keep]) ./ 2pi
        out["growth"] = real.(lam[keep])
        shapes = [AssemblyState(real.(V[:, i] .* exp(-im * angle(V[argmax(abs.(V[:, i])), i]))), sys, asm; prescribed_conditions=pcs) for i in keep]
        out["shapes"] = [[p.u for p in s.points] for s in shapes]
    end
    out
end

here = @__DIR__
cases = JSON.parsefile(joinpath(here, "cases.json"))
result = Dict{String,Any}()
for (name, c) in cases
    try
        t = @elapsed result[name] = solve(c)
        println(rpad(name, 34), " ok  ", round(t; digits=2), " s")
    catch e
        println(rpad(name, 34), " FAILED ", sprint(showerror, e)[1:min(end, 600)])
    end
end
open(io -> JSON.print(io, result), joinpath(here, "reference.json"), "w")
