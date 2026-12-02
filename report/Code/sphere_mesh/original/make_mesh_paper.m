function make_mesh_paper()
%MAKE_MESH_PAPER  Paper-style vector PDF of the unit-sphere surface mesh.
%
%   Builds the sphere mesh with build_sphere_mesh and writes a single
%   vector PDF (mesh_paper/ball_surface_mesh.pdf) styled to match the
%   ablation paper figures (white 5.0x3.2 in canvas, bold fonts).
%
%   Usage:
%       cd report/ball_surface
%       make_mesh_paper

    here    = fileparts(mfilename('fullpath'));
    out_dir = fullfile(here, 'mesh_paper');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    h0  = 0.15;
    msh = build_sphere_mesh(h0, false);

    fig = figure('Visible', 'off', 'Units', 'inches', ...
                 'Position', [0 0 5.0 3.2], 'Color', 'w');
    ax = axes(fig);
    trisurf(msh.t, msh.p(:,1), msh.p(:,2), msh.p(:,3), ...
            'FaceColor', [0.8 0.9 1], 'EdgeColor', 'k', 'FaceAlpha', 0.8, ...
            'Parent', ax);
    axis(ax, 'equal');
    axis(ax, 'off');
    view(ax, 135, 25);
    camlight(ax, 'headlight');
    lighting(ax, 'gouraud');
    material(ax, 'dull');
    set(ax, 'FontSize', 12, 'FontWeight', 'bold');
    title(ax, sprintf('ball\\_surface mesh  (h_0 = %.2f, N = %d)', h0, msh.N), ...
          'FontSize', 13, 'FontWeight', 'bold');

    outfile = fullfile(out_dir, 'ball_surface_mesh.pdf');
    exportgraphics(fig, outfile, 'ContentType', 'vector');
    close(fig);
    fprintf('Wrote %s\n', outfile);
end
