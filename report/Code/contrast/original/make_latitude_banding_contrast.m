function f = make_latitude_banding_contrast(Tmax, contrast)
%MAKE_LATITUDE_BANDING_CONTRAST  Latitude-banding kappa with adjustable contrast.
%
%   F = MAKE_LATITUDE_BANDING_CONTRAST(TMAX, CONTRAST) returns a function
%   handle @(x,y,z,t) producing the same three-band drifting pattern as
%   the default latitude_banding factory in DEFINE_KAPPA_LIST, but with
%   contrast = kappa_max / kappa_min set explicitly.
%
%   The contrast is realized by scaling BOTH ends about the geometric
%   mean: kmin = 1/sqrt(contrast), kmax = sqrt(contrast).  This keeps the
%   "typical" diffusivity O(1) across the contrast sweep instead of
%   inflating only the high end as contrast grows.
%
%   Inputs:
%     Tmax     - total simulation time (used for band-drift phase)
%     contrast - kappa_max / kappa_min (>= 1)

    if nargin < 2 || isempty(contrast), contrast = 60; end
    if contrast < 1
        error('make_latitude_banding_contrast:badContrast', ...
              'contrast must be >= 1, got %g', contrast);
    end

    kmin = 1 / sqrt(contrast);
    kmax = sqrt(contrast);
    band_width = 0.25;
    freqs = [sqrt(2), sqrt(3), sqrt(5)];

    f = @(x, y, z, t) latitude_banding_eval(x, y, z, t, Tmax, kmin, kmax, ...
                                            band_width, freqs);
end

function val = latitude_banding_eval(x, y, z, t, Tmax, kmin, kmax, bw, freqs)
    theta = acos(max(min(z, 1), -1));   % colatitude [0, pi]
    bump = zeros(size(x));

    base_positions = [pi/4, pi/2, 3*pi/4];

    for k = 1:3
        center = base_positions(k) + 0.5 * sin(2 * pi * freqs(k) * t / Tmax);
        center = max(0.1, min(pi - 0.1, center));

        dist = abs(theta - center);
        bump = bump + 0.5 + 0.5 * tanh((bw - dist) / 0.1);
    end

    bump = bump / 3;
    bump = min(bump, 1);
    val = kmin + (kmax - kmin) * bump;
end
