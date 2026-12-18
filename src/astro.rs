// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Astronomical calculations for realistic sun/moon/planet positioning.
//!
//! Based on VSOP87 planetary theory (Bretagnon & Francou 1988) and
//! ELP lunar theory (Chapront-Touze & Chapront 1988). Compact truncated
//! adaptation for real-time rendering.
//!
//! From PhysicalAtmosphere2 addon (GPL-3.0-or-later).

use std::f64::consts::PI;

/// Astronomical Unit in meters.
pub const AU_IN_METERS: f64 = 149_597_870_700.0;

/// Convert year/month/day/local_time/utc_zone to Julian Day.
pub fn julian_day(year: i32, month: u32, day: u32, local_time: f64, utc_zone: f64) -> f64 {
    // Convert calendar date to Julian Day using standard formula
    let y = if month <= 2 { year - 1 } else { year } as f64;
    let m = if month <= 2 { month as f64 + 12.0 } else { month as f64 };
    let d = day as f64;

    let a = (y / 100.0).floor();
    let b = 2.0 - a + (a / 4.0).floor();

    let jd = (365.25 * (y + 4716.0)).floor()
        + (30.6001 * (m + 1.0)).floor()
        + d
        + b
        - 1524.5;

    // Add fractional day
    let fractional_day = (local_time + utc_zone) / 24.0;
    jd + fractional_day
}

/// Normalize angle to [0, 2π).
pub fn normalize_radians(value: f64) -> f64 {
    ((value % (2.0 * PI)) + 2.0 * PI) % (2.0 * PI)
}

/// Mean obliquity of the ecliptic in radians (IAU formula).
pub fn mean_obliquity_radians(julian_centuries: f64) -> f64 {
    let t = julian_centuries;
    let seconds = 21.448 - t * (46.8150 + t * (0.00059 - t * 0.001813));
    let eps = 23.0 + (26.0 + seconds / 60.0) / 60.0;
    eps.to_radians()
}

/// Convert ecliptic coordinates to equatorial (RA, Dec).
pub fn ecliptic_to_equatorial(
    lon_rad: f64,
    lat_rad: f64,
    obliquity_rad: f64,
) -> (f64, f64) {
    let sin_eps = obliquity_rad.sin();
    let cos_eps = obliquity_rad.cos();
    let sin_lon = lon_rad.sin();
    let cos_lon = lon_rad.cos();
    let sin_lat = lat_rad.sin();
    let cos_lat = lat_rad.cos();

    let x = cos_lat * cos_lon;
    let y = cos_lat * sin_lon * cos_eps - sin_lat * sin_eps;
    let z = cos_lat * sin_lon * sin_eps + sin_lat * cos_eps;

    let mut ra = y.atan2(x);
    if ra < 0.0 {
        ra += 2.0 * PI;
    }
    let dec = z.asin();
    (ra, dec)
}

/// Convert Cartesian coordinates to RA/Dec/distance.
pub fn vector_to_radec(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let r = (x * x + y * y + z * z).sqrt();
    let mut ra = y.atan2(x);
    if ra < 0.0 {
        ra += 2.0 * PI;
    }
    let dec = (z / r).asin();
    (ra, dec, r)
}

/// Greenwich Mean Sidereal Time in radians.
pub fn gmst_radians(julian_day: f64) -> f64 {
    let t = (julian_day - 2_451_545.0) / 36_525.0;
    let gmst_deg = 280.46061837
        + 360.98564736629 * (julian_day - 2_451_545.0)
        + 0.000387933 * t * t
        - (t * t * t) / 38_710_000.0;
    (gmst_deg % 360.0).to_radians()
}

/// Convert RA/Dec to azimuth/elevation for an observer.
pub fn radec_to_az_el(
    ra_rad: f64,
    dec_rad: f64,
    distance_au: f64,
    julian_day: f64,
    latitude_deg: f64,
    longitude_deg: f64,
    observer_altitude_m: f64,
) -> (f64, f64) {
    let lat = latitude_deg.to_radians();
    let lon = longitude_deg.to_radians();
    let lst = normalize_radians(gmst_radians(julian_day) + lon);

    // Geocentric equatorial position
    let x = distance_au * dec_rad.cos() * ra_rad.cos();
    let y = distance_au * dec_rad.cos() * ra_rad.sin();
    let z = distance_au * dec_rad.sin();

    // Topocentric correction (spherical Earth + observer altitude)
    let observer_radius_au = (6378.137 + observer_altitude_m / 1000.0) / 149_597_870.7;
    let ox = observer_radius_au * lat.cos() * lst.cos();
    let oy = observer_radius_au * lat.cos() * lst.sin();
    let oz = observer_radius_au * lat.sin();

    let tx = x - ox;
    let ty = y - oy;
    let tz = z - oz;

    let east = -lst.sin() * tx + lst.cos() * ty;
    let north = -lat.sin() * lst.cos() * tx - lat.sin() * lst.sin() * ty + lat.cos() * tz;
    let up = lat.cos() * lst.cos() * tx + lat.cos() * lst.sin() * ty + lat.sin() * tz;

    let horiz = (east * east + north * north).sqrt();
    let elevation = up.atan2(horiz);
    let azimuth = (east.atan2(north) + 2.0 * PI) % (2.0 * PI);

    (azimuth, elevation)
}

/// Fixed star azimuth and elevation (no proper motion).
pub fn fixed_star_azimuth_elevation(
    ra_rad: f64,
    dec_rad: f64,
    year: i32,
    month: u32,
    day: u32,
    local_time: f64,
    latitude_deg: f64,
    longitude_deg: f64,
    utc_zone: f64,
    observer_altitude_m: f64,
) -> (f64, f64) {
    let jd = julian_day(year, month, day, local_time, utc_zone);
    radec_to_az_el(ra_rad, dec_rad, 1.0, jd, latitude_deg, longitude_deg, observer_altitude_m)
}

/// Sum a VSOP-style series: Σ A * cos(B + C * τ).
fn series_sum(terms: &[(f64, f64, f64)], tau: f64) -> f64 {
    terms.iter().map(|(a, b, c)| a * (b + c * tau).cos()).sum()
}

// Truncated VSOP87 terms for Earth's heliocentric position.
// These are compact subsets tuned for real-time viewport speed.

const L0: [(f64, f64, f64); 9] = [
    (175347046.0, 0.0, 0.0),
    (3341656.0, 4.6692568, 6283.07585),
    (34894.0, 4.6261, 12566.1517),
    (3497.0, 2.7441, 5753.3849),
    (3418.0, 2.8289, 3.5231),
    (3136.0, 3.6277, 77713.7715),
    (2676.0, 4.4181, 7860.4194),
    (2343.0, 6.1352, 3930.2097),
    (1324.0, 0.7425, 11506.7698),
];

const L1: [(f64, f64, f64); 8] = [
    (628331966747.0, 0.0, 0.0),
    (206059.0, 2.678235, 6283.07585),
    (4303.0, 2.6351, 12566.1517),
    (269.0, 1.257, 3.523),
    (229.0, 2.796, 3930.210),
    (174.0, 1.234, 77713.771),
    (132.0, 0.862, 11506.770),
    (119.0, 5.796, 1577.344),
];

const L2: [(f64, f64, f64); 5] = [
    (52919.0, 0.0, 0.0),
    (8720.0, 1.0721, 6283.0758),
    (309.0, 0.867, 12566.152),
    (27.0, 0.052, 3.523),
    (16.0, 1.234, 3930.210),
];

const B0: [(f64, f64, f64); 4] = [
    (280.0, 3.199, 84334.662),
    (102.0, 5.422, 5507.553),
    (80.0, 3.880, 5223.694),
    (44.0, 3.700, 2352.866),
];

const B1: [(f64, f64, f64); 2] = [
    (9.0, 3.900, 84334.662),
    (7.0, 1.200, 5223.694),
];

const R0: [(f64, f64, f64); 8] = [
    (100013989.0, 0.0, 0.0),
    (1670698.0, 3.0984635, 6283.07585),
    (3526.0, 0.0, 0.0),
    (3536.0, 1.797, 3.523),
    (2006.0, 0.999, 12566.152),
    (756.0, 2.573, 5507.553),
    (503.0, 4.189, 6283.076),
    (343.0, 6.009, 77713.771),
];

const R1: [(f64, f64, f64); 6] = [
    (103019.0, 1.107490, 6283.075850),
    (1721.0, 1.0644, 12566.1517),
    (702.0, 0.0, 0.0),
    (32.0, 0.0, 0.0),
    (31.0, 5.796, 1577.344),
    (29.0, 1.234, 3930.210),
];

const R2: [(f64, f64, f64); 3] = [
    (4359.0, 5.7846, 6283.0758),
    (124.0, 1.797, 12566.152),
    (23.0, 0.0, 0.0),
];

/// Compute Earth's heliocentric longitude (radians) using VSOP87.
pub fn earth_heliocentric_longitude(julian_centuries: f64) -> f64 {
    let tau = julian_centuries;
    let l0 = series_sum(&L0, tau);
    let l1 = series_sum(&L1, tau);
    let l2 = series_sum(&L2, tau);

    let lon = (l0 + l1 * tau + l2 * tau * tau) / 1e8;
    normalize_radians(lon)
}

/// Compute Earth's heliocentric latitude (radians) using VSOP87.
pub fn earth_heliocentric_latitude(julian_centuries: f64) -> f64 {
    let tau = julian_centuries;
    let b0 = series_sum(&B0, tau);
    let b1 = series_sum(&B1, tau);

    let lat = (b0 + b1 * tau) / 1e8;
    normalize_radians(lat)
}

/// Compute Earth-Sun distance (AU) using VSOP87.
pub fn earth_sun_distance_au(julian_centuries: f64) -> f64 {
    let tau = julian_centuries;
    let r0 = series_sum(&R0, tau);
    let r1 = series_sum(&R1, tau);
    let r2 = series_sum(&R2, tau);

    (r0 + r1 * tau + r2 * tau * tau) / 1e8
}

/// Compute Sun's geocentric position (azimuth, elevation) for an observer.
pub fn sun_azimuth_elevation(
    year: i32,
    month: u32,
    day: u32,
    local_time: f64,
    latitude_deg: f64,
    longitude_deg: f64,
    utc_zone: f64,
    observer_altitude_m: f64,
) -> (f64, f64) {
    let jd = julian_day(year, month, day, local_time, utc_zone);
    let t = (jd - 2_451_545.0) / 36_525.0;

    // Earth's heliocentric position
    let lon = earth_heliocentric_longitude(t);
    let lat = earth_heliocentric_latitude(t);
    let dist = earth_sun_distance_au(t);

    // Sun is opposite to Earth from the Sun's perspective
    let sun_lon = normalize_radians(lon + PI);
    let sun_lat = -lat;

    // Convert to equatorial
    let eps = mean_obliquity_radians(t);
    let (ra, dec) = ecliptic_to_equatorial(sun_lon, sun_lat, eps);

    // Convert to horizontal
    radec_to_az_el(ra, dec, dist, jd, latitude_deg, longitude_deg, observer_altitude_m)
}

/// Julian centuries from J2000.0.
pub fn julian_centuries(julian_day: f64) -> f64 {
    (julian_day - 2_451_545.0) / 36_525.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_radians() {
        assert!((normalize_radians(0.0)).abs() < 1e-10);
        assert!((normalize_radians(2.0 * PI) - 0.0).abs() < 1e-10);
        assert!((normalize_radians(-PI) - PI).abs() < 1e-10);
    }

    #[test]
    fn test_julian_day_j2000() {
        // J2000.0 is JD 2451545.0 = 2000-01-01 12:00 TT
        let jd = julian_day(2000, 1, 1, 12.0, 0.0);
        assert!((jd - 2_451_545.0).abs() < 0.01);
    }

    #[test]
    fn test_gmst() {
        // At J2000.0, GMST should be approximately 280.46 degrees
        let gmst = gmst_radians(2_451_545.0);
        let gmst_deg = gmst.to_degrees();
        assert!((gmst_deg - 280.46).abs() < 1.0);
    }

    #[test]
    fn test_sun_position_reasonable() {
        // Test sun position at equinox (should be near celestial equator)
        let (az, el) = sun_azimuth_elevation(
            2024, 3, 20, // Spring equinox
            12.0, // noon
            0.0,  // equator
            0.0,  // prime meridian
            0.0,  // UTC
            0.0,  // sea level
        );
        // Sun should be high in the sky at equator on equinox at noon
        assert!(el > 0.5); // Elevation should be significant
    }
}
