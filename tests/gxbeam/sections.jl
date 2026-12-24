# Section stiffness of the layouts in sections.json by 2D finite elements (GXBeam).
#   julia --project=tests/gxbeam tests/gxbeam/sections.jl
using GXBeam, LinearAlgebra, JSON

# Union of rectangles [y1, y2, z1, z2], meshed on the grid of all their edges.
function mesh(rects, h, mat)
    line(i) = begin
        c = sort(unique(round.(vcat([[r[i], r[i+1]] for r in rects]...); digits=9)))
        # two elements through each wall, elements of size h elsewhere
        vcat([collect(range(a, b; length=max(3, ceil(Int, (b - a) / h) + 1)))[1:end-1] for (a, b) in zip(c[1:end-1], c[2:end])]..., c[end])
    end
    ys, zs = line(1), line(3)
    nodes, elements, id = Node{Float64}[], MeshElement{Float64}[], Dict{Tuple{Int,Int},Int}()
    at(i, j) = get!(id, (i, j)) do
        push!(nodes, Node(ys[i], zs[j])); length(nodes)
    end
    for i in 1:length(ys)-1, j in 1:length(zs)-1
        y, z = (ys[i] + ys[i+1]) / 2, (zs[j] + zs[j+1]) / 2
        any(r[1] < y < r[2] && r[3] < z < r[4] for r in rects) || continue
        push!(elements, MeshElement([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], mat, 0.0))
    end
    nodes, elements
end

out = Dict{String,Any}()
for (name, c) in JSON.parsefile(joinpath(@__DIR__, "sections.json"))
    E, G, rho = c["E"], c["G"], c["rho"]
    nu = E / (2G) - 1
    mat = Material(E, E, E, G, G, G, nu, nu, nu, rho)
    nodes, elements = mesh([Float64.(r) for r in c["rects"]], c["h"], mat)
    S, sc, tc = compliance_matrix(nodes, elements; shear_center=false)
    M, _ = mass_matrix(nodes, elements)
    out[name] = Dict("S" => [S[i, :] for i in 1:6], "M" => [M[i, :] for i in 1:6])
    println(rpad(name, 24), length(nodes), " nodes")
end
open(io -> JSON.print(io, out), joinpath(@__DIR__, "sections_reference.json"), "w")
