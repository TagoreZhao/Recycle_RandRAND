function mesh = build_sphere_mesh(h0, visualize_mesh)
%BUILD_SPHERE_MESH  Build a triangular surface mesh of the unit sphere.
%   MESH = BUILD_SPHERE_MESH(H0, VISUALIZE_MESH)
%
%   Uses distmeshsurface to triangulate the surface of the unit sphere,
%   then assembles mass and Laplace-Beltrami stiffness matrices via
%   assemble_fem_struct_surface.
%
%   The sphere is a closed manifold: Bdry = [], IN = (1:N)'.
%
%   Inputs:
%     h0             - target edge length (default 0.15)
%     visualize_mesh - show distmesh live plot (default false)
%
%   Output:
%     mesh - struct compatible with solve_deflate_M_P_surface

    import src.discretization.*

    if nargin < 1 || isempty(h0), h0 = 0.15; end
    if nargin < 2 || isempty(visualize_mesh), visualize_mesh = false; end

    % Suppress distmesh live plotting if not visualizing
    if ~visualize_mesh
        prev_vis = get(0, 'DefaultFigureVisible');
        set(0, 'DefaultFigureVisible', 'off');
    end

    fd = @(p) dsphere(p, 0, 0, 0, 1);
    [p, t] = distmeshsurface(fd, @huniform, h0, 1.1*[-1,-1,-1; 1,1,1]);

    if ~visualize_mesh
        set(0, 'DefaultFigureVisible', prev_vis);
    end

    % Closed surface: all nodes are interior
    N = size(p, 1);
    Bdry = [];
    IN   = (1:N)';

    mesh = assemble_fem_struct_surface(p, t, Bdry, IN);

    fprintf('  Sphere mesh: N=%d, M=%d, numIN=%d, numB=%d\n', ...
        mesh.N, mesh.M, mesh.numIN, mesh.numB);
end
