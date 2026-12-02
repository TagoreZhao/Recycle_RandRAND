function kappas = define_kappa_list(dt)
%DEFINE_KAPPA_LIST  Sphere-specific kappa factory functions.
%
%   kappas = define_kappa_list(dt)
%
%   Returns 5 kappa functions designed to exploit the unit sphere's
%   geometry (poles, equator, great circles, hemispheres) to maximally
%   stress preconditioner recycling.  Each uses high contrast,
%   monotonic/irreversible transitions, and incommensurate frequencies
%   to make the deflation subspace stale as fast as possible.
%
%   Inputs:
%     dt - time step size (kept for interface compatibility)
%
%   Factory signature: @(cx, cy, sx, sy, sr, Tmax) -> @(x, y, z, t)
%   All kappa values are positive (required for SPD).

if nargin < 1 || isempty(dt), dt = 1; end %#ok<NASGU>

kappas = {};

%% 1. polar_cap_migration
kappas{end+1}.name    = 'polar_cap_migration';
kappas{end}.label   = 'Polar cap migration (50:1)';
kappas{end}.factory = @(cx, cy, sx, sy, sr, Tmax) ...
    make_polar_cap_migration(Tmax);

%% 2. rotating_dipole
kappas{end+1}.name    = 'rotating_dipole';
kappas{end}.label   = 'Rotating dipole (40:1)';
kappas{end}.factory = @(cx, cy, sx, sy, sr, Tmax) ...
    make_rotating_dipole(Tmax);

%% 3. latitude_banding
kappas{end+1}.name    = 'latitude_banding';
kappas{end}.label   = 'Latitude banding (60:1)';
kappas{end}.factory = @(cx, cy, sx, sy, sr, Tmax) ...
    make_latitude_banding(Tmax);

%% 4. spherical_harmonic_perturbation
kappas{end+1}.name    = 'spherical_harmonic_perturbation';
kappas{end}.label   = 'Spherical harmonic perturbation (70:1)';
kappas{end}.factory = @(cx, cy, sx, sy, sr, Tmax) ...
    make_spherical_harmonic_perturbation(Tmax);

%% 5. tectonic_hotspots
kappas{end+1}.name    = 'tectonic_hotspots';
kappas{end}.label   = 'Tectonic hotspots (80:1)';
kappas{end}.factory = @(cx, cy, sx, sy, sr, Tmax) ...
    make_tectonic_hotspots(Tmax);

kappas = kappas(:);

end

%==========================================================================
%  Kappa factory functions
%==========================================================================

function f = make_polar_cap_migration(Tmax)
%POLAR_CAP_MIGRATION  High-kappa cap that drifts from north to south pole.
%   Contrast 50:1.  Monotonic drift ensures the deflation subspace goes
%   stale continuously — the eigenstructure shifts as the cap sweeps
%   through every latitude band.
    kmin = 1;
    contrast = 50;
    cap_halfwidth = pi / 6;   % angular half-width of the cap

    f = @(x, y, z, t) polar_cap_eval(x, y, z, t, Tmax, kmin, contrast, cap_halfwidth);
end

function val = polar_cap_eval(x, y, z, t, Tmax, kmin, contrast, hw)
    % Colatitude of each point
    theta = acos(max(min(z, 1), -1));

    % Cap center drifts monotonically from near north pole to near south pole
    progress = t / Tmax;
    cap_center = 0.1 + (pi - 0.2) * (3 * progress.^2 - 2 * progress.^3);

    % Smooth tanh transition
    dist = abs(theta - cap_center);
    mask = 0.5 + 0.5 * tanh((hw - dist) / 0.15);

    val = kmin * (1 + (contrast - 1) * mask);
end

%--------------------------------------------------------------------------

function f = make_rotating_dipole(Tmax)
%ROTATING_DIPOLE  Two antipodal hotspots rotating around the equator.
%   Contrast 40:1.  Golden-ratio rotation ensures the pattern never
%   repeats.  Radial wobble (colatitude oscillation) at sqrt(2) frequency
%   breaks any residual symmetry.
    kmin = 1;
    contrast = 40;
    phi_golden = (1 + sqrt(5)) / 2;
    wobble_freq = sqrt(2);
    spot_width = 0.4;   % geodesic angular half-width in radians

    f = @(x, y, z, t) rotating_dipole_eval(x, y, z, t, Tmax, kmin, contrast, ...
        phi_golden, wobble_freq, spot_width);
end

function val = rotating_dipole_eval(x, y, z, t, Tmax, kmin, contrast, ...
        phi_golden, wobble_freq, spot_width)
    bump = zeros(size(x));

    % Two antipodal hotspot centers
    azimuth = phi_golden * 2 * pi * t / Tmax;
    wobble  = 0.3 * sin(2 * pi * wobble_freq * t / Tmax);
    colat   = pi/2 + wobble;   % near equator with wobble

    for sign_k = [1, -1]
        cx = sin(colat) * cos(azimuth + (sign_k == -1) * pi);
        cy = sin(colat) * sin(azimuth + (sign_k == -1) * pi);
        cz = sign_k * cos(colat);

        % Geodesic distance
        dot_prod = x * cx + y * cy + z * cz;
        dot_prod = max(min(dot_prod, 1), -1);
        geo_dist = acos(dot_prod);

        bump = bump + exp(-geo_dist.^2 / (2 * spot_width^2));
    end

    bump = min(bump, 1);
    val = kmin * (1 + (contrast - 1) * bump);
end

%--------------------------------------------------------------------------

function f = make_latitude_banding(Tmax)
%LATITUDE_BANDING  Three bands of high kappa at drifting latitudes.
%   Contrast 60:1.  Band positions drift with incommensurate sqrt(prime)
%   frequencies so they occasionally overlap (compound contrast) and
%   sometimes separate.
    kmin = 1;
    contrast = 60;
    band_width = 0.25;    % angular half-width in radians
    freqs = [sqrt(2), sqrt(3), sqrt(5)];

    f = @(x, y, z, t) latitude_banding_eval(x, y, z, t, Tmax, kmin, contrast, ...
        band_width, freqs);
end

function val = latitude_banding_eval(x, y, z, t, Tmax, kmin, contrast, bw, freqs)
    theta = acos(max(min(z, 1), -1));   % colatitude [0, pi]
    bump = zeros(size(x));

    base_positions = [pi/4, pi/2, 3*pi/4];  % initial band colatitudes

    for k = 1:3
        % Band center drifts with incommensurate frequency
        center = base_positions(k) + 0.5 * sin(2 * pi * freqs(k) * t / Tmax);
        center = max(0.1, min(pi - 0.1, center));  % keep on sphere

        dist = abs(theta - center);
        bump = bump + 0.5 + 0.5 * tanh((bw - dist) / 0.1);
    end

    bump = bump / 3;   % normalize so max ~ 1
    bump = min(bump, 1);
    val = kmin * (1 + (contrast - 1) * bump);
end

%--------------------------------------------------------------------------

function f = make_spherical_harmonic_perturbation(Tmax)
%SPHERICAL_HARMONIC_PERTURBATION  Kappa from time-varying spherical harmonics.
%   Contrast 70:1.  Uses real spherical harmonics up to l=3 computed
%   directly from Cartesian coordinates.  Coefficients drift with
%   sqrt(prime) frequencies so the dominant mode keeps changing —
%   the eigenstructure rotates through very different configurations.
    kmin = 1;
    contrast = 70;
    % Frequencies for each harmonic coefficient (9 harmonics for l=0..3)
    coeff_freqs = sqrt([2, 3, 5, 7, 11, 13, 17, 19, 23]);

    f = @(x, y, z, t) sph_harm_eval(x, y, z, t, Tmax, kmin, contrast, coeff_freqs);
end

function val = sph_harm_eval(x, y, z, t, Tmax, kmin, contrast, cf)
    % Real spherical harmonics from Cartesian coordinates (unit sphere)
    % l=0: Y_00 = 1
    % l=1: Y_10 = z,  Y_11 = x,  Y_1m1 = y
    % l=2: Y_20 = (3z^2-1)/2,  Y_21 = xz,  Y_2m1 = yz,
    %      Y_22 = x^2-y^2,  Y_2m2 = 2xy
    % We use l=1..3 (skip l=0 which is constant)

    Y = zeros(numel(x), 9);
    Y(:,1) = z;                          % Y_10
    Y(:,2) = x;                          % Y_11
    Y(:,3) = y;                          % Y_1m1
    Y(:,4) = (3*z.^2 - 1) / 2;          % Y_20
    Y(:,5) = x .* z;                     % Y_21
    Y(:,6) = y .* z;                     % Y_2m1
    Y(:,7) = x.^2 - y.^2;               % Y_22
    Y(:,8) = 2 * x .* y;                % Y_2m2
    Y(:,9) = z .* (5*z.^2 - 3) / 2;     % Y_30

    % Time-varying coefficients
    coeffs = zeros(9, 1);
    for k = 1:9
        coeffs(k) = sin(2 * pi * cf(k) * t / Tmax + cf(k));
    end

    % Weighted combination
    raw = Y * coeffs;

    % Map to [0, 1] via squared normalized value
    raw = raw / max(abs(raw) + 1e-12);
    pattern = raw.^2;

    val = kmin * (1 + (contrast - 1) * pattern);
end

%--------------------------------------------------------------------------

function f = make_tectonic_hotspots(Tmax)
%TECTONIC_HOTSPOTS  12 independently switching hotspots at icosahedron vertices.
%   Contrast 80:1.  Each hotspot switches on/off with its own sqrt(prime)
%   frequency, giving 2^12 = 4096 combinatorial states.  Uses geodesic
%   distance for Gaussian falloff.
    kmin = 1;
    contrast = 80;
    hotspot_width = 0.35;   % geodesic angular half-width in radians

    % Icosahedron vertices on unit sphere (golden ratio construction)
    phi = (1 + sqrt(5)) / 2;
    verts = [ 0,  1,  phi;
              0, -1,  phi;
              0,  1, -phi;
              0, -1, -phi;
              1,  phi,  0;
             -1,  phi,  0;
              1, -phi,  0;
             -1, -phi,  0;
              phi,  0,  1;
             -phi,  0,  1;
              phi,  0, -1;
             -phi,  0, -1];
    % Normalize to unit sphere
    verts = verts ./ vecnorm(verts, 2, 2);
    nh = size(verts, 1);  % 12

    % Incommensurate frequencies from sqrt(primes)
    primes_list = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    freq_a = sqrt(primes_list(1:nh));
    freq_b = sqrt(primes_list(mod((nh:2*nh-1), numel(primes_list)) + 1));

    % Phase offsets via golden ratio
    phase_offsets = (0:nh-1)' * phi * 2 * pi;

    f = @(x, y, z, t) tectonic_eval(x, y, z, t, verts, freq_a, freq_b, ...
        phase_offsets, hotspot_width, Tmax, kmin, contrast);
end

function val = tectonic_eval(x, y, z, t, centers, freq_a, freq_b, ...
        phase_offsets, hw, Tmax, kmin, contrast)
    nh = size(centers, 1);
    bump = zeros(size(x));

    for j = 1:nh
        % Independent on/off switching
        osc_a = tanh(8 * sin(2*pi*freq_a(j)*t/Tmax + phase_offsets(j)));
        osc_b = tanh(8 * cos(2*pi*freq_b(j)*t/Tmax + phase_offsets(j)*0.7));
        activation = max(0, osc_a * osc_b);

        % Geodesic distance from hotspot center
        dot_prod = x * centers(j,1) + y * centers(j,2) + z * centers(j,3);
        dot_prod = max(min(dot_prod, 1), -1);
        geo_dist = acos(dot_prod);

        bump = bump + activation * exp(-geo_dist.^2 / (2 * hw^2));
    end

    bump = min(bump, 1);
    val = kmin * (1 + (contrast - 1) * bump);
end
