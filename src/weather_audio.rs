//! Procedural stereo weather and thunder audio synthesizer at 48 kHz (pure Rust, zero samples).
//!
//! Ported from AllWeatherJS's deterministic DSP model (MIT):
//! - Broad overlapping filtered noise bands for rain spray, foliage rustle, roof resonance, wind wash,
//!   and a tuned wind-howl resonator modulated by aperiodic smoothstep drift (no periodic LFOs).
//! - Fixed-size 20-voice impact pool for rain droplets, roof impacts, eaves drips (with satellite splash),
//!   downpipe trickle, and dry leaf crackle.
//! - Directional gust wash with equal-power stereo panning.
//! - Physical thunder discharge: broadband splintering crackle, delayed low-frequency pressure body
//!   with valley-cluster claps, 8 filtered stereo reflections, distance air-absorption rolloff,
//!   shelter damping, and automatic weather-bed ducking.
//! - Soft limiter above 0.72 so overlapping discharges never hard-clip.

use serde::Deserialize;
use std::f32::consts::{FRAC_PI_4, TAU};

pub const SAMPLE_RATE: u32 = 48_000;
const CONTROL_FRAMES: usize = 64;
const THUNDER_ENVELOPE_RATE: f32 = 256.0;
const THUNDER_REFLECTION_SECONDS: [f32; 8] = [0.17, 0.29, 0.46, 0.70, 1.01, 1.42, 1.96, 2.62];
const THUNDER_REFLECTION_GAINS: [f32; 8] = [0.34, 0.27, 0.22, 0.17, 0.13, 0.095, 0.068, 0.046];
const THUNDER_REFLECTION_SIDES: [f32; 8] = [0.27, -0.23, 0.20, -0.17, 0.14, -0.12, 0.09, -0.07];
const SPEED_OF_SOUND: f32 = 343.0;

#[inline]
fn partial(hz: f32, rate: f32) -> f32 {
    1.0 - (-TAU * hz / rate).exp()
}

#[inline]
fn fade(x: f32, y: f32, t: f32) -> f32 {
    x + (y - x) * t
}

#[inline]
fn limit(x: f32) -> f32 {
    let over = x.abs() - 0.72;
    if over <= 0.0 {
        x
    } else {
        x.signum() * (0.72 + 0.24 * over / (0.24 + over))
    }
}

/// Deterministic Xorshift32 PRNG matching AllWeatherJS's `random(seed)`.
#[derive(Clone, Debug)]
struct XorRng {
    state: u32,
}

impl XorRng {
    fn new(seed: u32) -> Self {
        let s = if seed == 0 { 0x7bd4_914f } else { seed };
        Self { state: s }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f64 / 4_294_967_296.0) as f32
    }
}

/// Aperiodic smoothstep modulator interpolating between fresh random targets.
struct Drift {
    u: f32,
    start: f32,
    end: f32,
    speed: f32,
    seconds: f32,
    rate: f32,
}

impl Drift {
    fn new(rng: &mut XorRng, seconds: f32, rate: f32) -> Self {
        Self {
            u: 1.0,
            start: 0.0,
            end: rng.next_f32(),
            speed: 0.0,
            seconds,
            rate,
        }
    }

    fn next(&mut self, rng: &mut XorRng) -> f32 {
        if self.u >= 1.0 {
            self.start = self.end;
            self.end = rng.next_f32();
            self.speed = CONTROL_FRAMES as f32 / (self.rate * self.seconds * (0.45 + rng.next_f32()));
            self.u -= 1.0;
        }
        self.u += self.speed;
        let t = self.u;
        fade(self.start, self.end, t * t * (3.0 - 2.0 * t))
    }
}

/// Soft filtered broadband air for directional gusts.
struct WindWash {
    rng: XorRng,
    slow: f32,
    body: f32,
    low: f32,
    mid: f32,
}

impl WindWash {
    fn new(rate: f32, seed: u32) -> Self {
        Self {
            rng: XorRng::new(seed),
            slow: partial(360.0, rate),
            body: partial(1320.0, rate),
            low: 0.0,
            mid: 0.0,
        }
    }

    #[inline]
    fn next(&mut self) -> f32 {
        let x = 2.0 * self.rng.next_f32() - 1.0;
        self.low += self.slow * (x - self.low);
        self.mid += self.body * (x - self.mid);
        1.65 * self.low + 0.74 * (self.mid - self.low)
    }
}

#[derive(Default, Clone, Copy)]
struct BandMix {
    spray: f32,
    rustle: f32,
    roof: f32,
    wind: f32,
    tone: f32,
}

/// Multi-band filtered noise + resonant wind-tone channel.
struct TextureChan {
    rng: XorRng,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    r: f32,
    detune: f32,
    rate: f32,
    spray: f32,
    rustle: f32,
    roof: f32,
    wind: f32,
    dc: f32,
    y: f32,
    z: f32,
    tone: f32,
    exciter: f32,
}

impl TextureChan {
    fn new(rate: f32, seed: u32, detune: f32) -> Self {
        Self {
            rng: XorRng::new(seed),
            a: partial(6850.0, rate),
            b: partial(2380.0, rate),
            c: partial(680.0, rate),
            d: partial(187.0, rate),
            e: partial(39.0, rate),
            r: (-TAU * 45.0 / rate).exp(),
            detune,
            rate,
            spray: 0.0,
            rustle: 0.0,
            roof: 0.0,
            wind: 0.0,
            dc: 0.0,
            y: 0.0,
            z: 0.0,
            tone: 0.0,
            exciter: 0.0,
        }
    }

    fn tune(&mut self, hz: f32) {
        let omega = TAU * hz * self.detune / self.rate;
        self.tone = 2.0 * self.r * omega.cos();
        self.exciter = (1.0 - self.r) * omega.sin();
    }

    #[inline]
    fn next(&mut self, mix: &BandMix) -> f32 {
        let x = 2.0 * self.rng.next_f32() - 1.0;
        self.spray += self.a * (x - self.spray);
        self.rustle += self.b * (self.spray - self.rustle);
        self.roof += self.c * (self.rustle - self.roof);
        self.wind += self.d * (self.roof - self.wind);
        self.dc += self.e * (self.wind - self.dc);
        let ring = self.tone * self.y - self.r * self.r * self.z + self.exciter * x;
        self.z = self.y;
        self.y = ring;
        (self.spray - self.rustle) * mix.spray
            + (self.rustle - self.roof) * mix.rustle
            + (self.roof - self.wind) * mix.roof
            + (self.wind - self.dc) * mix.wind
            + ring * mix.tone
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImpactKind {
    Rain,
    Roof,
    Eaves,
    Pipe,
    Leaf,
}

#[derive(Default, Clone, Copy)]
struct ImpactVoice {
    frames: i32,
    y: f32,
    z: f32,
    step: f32,
    target: f32,
    damping: f32,
    grit: f32,
    loss: f32,
    splash: bool,
    lag: i32,
    bump: f32,
    last: f32,
    coefficient: f32,
    loss2: f32,
    left: f32,
    right: f32,
}

/// Fixed 20-voice droplet and foliage impact pool.
struct ImpactPool {
    rng: XorRng,
    rate: f32,
    bend: f32,
    pool: [ImpactVoice; 20],
    active: usize,
}

impl ImpactPool {
    fn new(rate: f32, seed: u32) -> Self {
        Self {
            rng: XorRng::new(seed),
            rate,
            bend: partial(19.0, rate),
            pool: [ImpactVoice::default(); 20],
            active: 0,
        }
    }

    fn tap(&mut self, kind: ImpactKind, amount: f32) {
        if self.active >= self.pool.len() {
            return;
        }
        let size = self.rng.next_f32();
        let depth = self.rng.next_f32();
        let mut pan = 2.0 * self.rng.next_f32() - 1.0;
        let (hz, decay, sweep, grit, level) = match kind {
            ImpactKind::Eaves => (533.0 + 1530.0 * size, 0.006 + 0.009 * depth, 0.13 + 0.22 * size, 0.92, 0.168),
            ImpactKind::Pipe => {
                pan = 0.49 + 0.19 * pan;
                (278.0 + 911.0 * size, 0.005 + 0.007 * depth, 0.064 + 0.092 * size, 1.09, 0.078)
            }
            ImpactKind::Roof => (210.0 + 640.0 * size, 0.004 + 0.009 * depth, 0.032, 1.24, 0.073),
            ImpactKind::Leaf => (1500.0, 0.006 + 0.009 * depth, 0.0, 1.0, 0.046),
            ImpactKind::Rain => (710.0 + 2340.0 * size, 0.0018 + 0.004 * depth, 0.16, 1.24, 0.084),
        };
        let angle = TAU * (hz / self.rate).min(0.29);
        let r = (-1.0 / (decay * self.rate)).exp();
        let gain = level * amount * (0.28 + 0.72 * depth * depth);
        let v = &mut self.pool[self.active];
        self.active += 1;
        v.frames = (6.0 * decay * self.rate).ceil() as i32;
        v.y = match kind {
            ImpactKind::Leaf => 0.0,
            ImpactKind::Eaves => angle.sin() * 0.61,
            _ => angle.sin(),
        };
        v.z = 0.0;
        v.step = 2.0 * r * angle.cos();
        v.target = 2.0 * r * (angle * (1.0 + sweep)).cos();
        v.damping = r * r;
        v.grit = grit;
        v.loss = if kind == ImpactKind::Leaf {
            r
        } else {
            (-1.0 / (self.rate * 0.0024)).exp()
        };
        v.splash = kind == ImpactKind::Eaves;
        if v.splash {
            let pitch = TAU * (204.0 + 468.0 * depth) / self.rate;
            let sustain = (-1.0 / (self.rate * 0.008)).exp();
            v.lag = ((0.007 + 0.017 * size) * self.rate).round() as i32;
            v.bump = pitch.sin() * 0.52;
            v.last = 0.0;
            v.coefficient = 2.0 * sustain * pitch.cos();
            v.loss2 = sustain * sustain;
        }
        v.left = gain * (1.0 - pan).max(0.0).sqrt();
        v.right = gain * (1.0 + pan).max(0.0).sqrt();
    }

    #[inline]
    fn add_sample(&mut self, l: &mut f32, r: &mut f32) {
        let mut j = self.active;
        while j > 0 {
            j -= 1;
            let noise = 2.0 * self.rng.next_f32() - 1.0;
            let v = &mut self.pool[j];
            let mut x = v.y + v.grit * noise;
            if v.splash {
                v.lag -= 1;
                if v.lag == 0 {
                    v.grit += 0.25;
                }
                x += v.bump;
                let bump = v.coefficient * v.bump - v.loss2 * v.last;
                v.last = v.bump;
                v.bump = bump;
            }
            v.grit *= v.loss;
            let y = v.step * v.y - v.damping * v.z;
            v.z = v.y;
            v.y = y;
            v.step += self.bend * (v.target - v.step);
            *l += x * v.left;
            *r += x * v.right;
            v.frames -= 1;
            if v.frames <= 0 {
                self.active -= 1;
                self.pool[j] = self.pool[self.active];
            }
        }
    }
}

/// Parameters describing one thunder discharge event.
#[derive(Deserialize, Clone, Copy, Debug)]
#[serde(deny_unknown_fields)]
pub struct ThunderStrike {
    /// Flash time in seconds (sound arrives at `at + distance / 343` unless `arrival` is explicitly set).
    #[serde(default)]
    pub at: f32,
    /// Explicit acoustic arrival time in seconds (overrides `at + distance / 343`).
    #[serde(default)]
    pub arrival: Option<f32>,
    /// Distance from strike to listener in metres (controls air absorption, delay, and decay).
    #[serde(default = "d_thunder_dist")]
    pub distance: f32,
    /// Stereo pan in [-1, +1] (-1 left, +1 right).
    #[serde(default)]
    pub pan: f32,
    /// Relative discharge strength in [0, 1].
    #[serde(default = "d_thunder_strength")]
    pub strength: f32,
}

fn d_thunder_dist() -> f32 { 686.0 }
fn d_thunder_strength() -> f32 { 0.85 }

impl ThunderStrike {
    pub fn arrival_sec(&self) -> f32 {
        self.arrival.unwrap_or_else(|| self.at + self.distance.max(0.0) / SPEED_OF_SOUND)
    }

    /// Compute distance and stereo pan from 3D strike and listener world coordinates (Z-up in Lampião).
    pub fn from_world(flash_time: f32, strike: [f32; 3], listener: [f32; 3], right: [f32; 3], strength: f32) -> Self {
        let dx = strike[0] - listener[0];
        let dy = strike[1] - listener[1];
        let dz = strike[2] - listener[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let pan = if dist > 1e-4 {
            ((dx * right[0] + dy * right[1] + dz * right[2]) / dist).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        Self {
            at: flash_time,
            arrival: None,
            distance: dist,
            pan,
            strength: strength.clamp(0.0, 1.0),
        }
    }
}

struct Discharge {
    rng: XorRng,
    rate: f32,
    start: i64,
    end: i64,
    distance_gain: f32,
    level: f32,
    crack_air: f32,
    body_air: f32,
    left_pan: f32,
    right_pan: f32,
    crack_rate: f32,
    crack: Vec<f32>,
    body: Vec<f32>,
    duck: Vec<f32>,
    echo: Vec<f32>,
    echo_delay: [usize; 8],
    echo_gain: [f32; 8],
    echo_left: [f32; 8],
    echo_right: [f32; 8],
    echo_cut: [f32; 8],
    echo_state: [f32; 8],
    low_cut: f32,
    deep_cut: f32,
    body_cut: f32,
    presence_cut: f32,
    high_cut: f32,
    echo_feed_cut: f32,
    dc_cut: f32,
    shelter_rate: f32,
    low: f32,
    deep: f32,
    chest: f32,
    mid: f32,
    presence: f32,
    high: f32,
    dc: f32,
    echo_feed: f32,
    inside: Option<f32>,
}

impl Discharge {
    fn new(strike: ThunderStrike, rate: f32, seed: u32) -> Self {
        let mut rng = XorRng::new(seed);
        let arrival = strike.arrival_sec().max(0.0);
        let start = (arrival * rate).round() as i64;
        let metres = strike.distance.max(0.0);
        let air = 1.0 / (1.0 + metres / 430.0);
        let pan = strike.pan.clamp(-1.0, 1.0);
        let strength = strike.strength.clamp(0.0, 1.0);
        let distance_gain = strength / 1.0f32.hypot(metres / 1660.0);
        let level = 0.36 * (rate / 48_000.0).sqrt() * distance_gain;
        let crack_air = air.powf(0.78);
        let body_air = air.powf(0.32);
        let left_pan = (1.0 - 0.88 * pan).max(0.0).sqrt();
        let right_pan = (1.0 + 0.88 * pan).max(0.0).sqrt();

        let crack_rate = rate.min(8000.0);
        let crack_len = (0.23 * crack_rate).ceil() as usize + 1;
        let mut crack = vec![0.0f32; crack_len];
        for (i, slot) in crack.iter_mut().enumerate().skip(1) {
            let t = i as f32 / crack_rate;
            *slot = (1.0 - (-t / 0.0008).exp()) * (-t / 0.052).exp();
        }
        for _ in 0..30 {
            let center = ((0.003 + 0.16 * rng.next_f32().powf(1.18)) * crack_rate).round() as usize;
            let decay = (0.002 + 0.009 * rng.next_f32()) * crack_rate;
            let amount = 0.07 + 0.24 * rng.next_f32();
            let end = crack.len().min(center + (5.5 * decay).ceil() as usize);
            let mut tail = amount;
            let loss = (-1.0 / decay).exp();
            let start_i = center.min(crack.len());
            for slot in &mut crack[start_i..end] {
                *slot += tail;
                tail *= loss;
            }
        }

        let body_len = (4.3 * THUNDER_ENVELOPE_RATE).ceil() as usize + 1;
        let mut body = vec![0.0f32; body_len];
        let body_decay = 1.14 + 1.69 * (1.0 - air);
        let claps = [
            (0.0, 1.0, 0.14),
            (0.105 + rng.next_f32() * 0.17, 0.78, 0.23),
            (0.42 + rng.next_f32() * 0.25, 0.60, 0.28),
            (1.0 + rng.next_f32() * 0.49, 0.64, 0.37),
            (1.95 + rng.next_f32() * 0.54, 0.48, 0.47),
        ];
        for (i, slot) in body.iter_mut().enumerate() {
            let t = i as f32 / THUNDER_ENVELOPE_RATE - 0.025;
            if t > 0.0 {
                let tail = if t > 3.9 { ((4.3 - t) / 0.4).max(0.0) } else { 1.0 };
                let mut rumble = 0.41 * (-t / body_decay).exp();
                for &(time, gain, decay) in &claps {
                    let age = t - time;
                    if age >= 0.0 {
                        rumble += gain * (1.0 - (-age / (0.009 + time * 0.1)).exp()) * (-age / decay).exp();
                    }
                }
                *slot = (1.0 - (-t / 0.016).exp()) * rumble * tail;
            }
        }

        let duck_len = (4.0 * THUNDER_ENVELOPE_RATE) as usize + 1;
        let mut duck = vec![0.0f32; duck_len];
        for (i, slot) in duck.iter_mut().enumerate() {
            let t = i as f32 / THUNDER_ENVELOPE_RATE;
            let onset = 1.0 - (-t / 0.006).exp();
            *slot = onset * (0.53 * (-t / 0.26).exp() + 0.57 * (-(t - 0.035).max(0.0) / 1.06).exp());
        }

        let echo = vec![0.0f32; (rate * 3.75).ceil() as usize];
        let mut echo_delay = [0usize; 8];
        let mut echo_gain = [0.0f32; 8];
        let mut echo_left = [0.0f32; 8];
        let mut echo_right = [0.0f32; 8];
        let mut echo_cut = [0.0f32; 8];
        let delay_scale = 0.82 + 0.58 * (1.0 - air);
        let mut echo_hz = 460.0 + 1950.0 * air;
        for i in 0..8 {
            echo_delay[i] = (THUNDER_REFLECTION_SECONDS[i] * delay_scale * rate).round() as usize;
            echo_gain[i] = THUNDER_REFLECTION_GAINS[i];
            let echo_pan = (pan * 0.72 + THUNDER_REFLECTION_SIDES[i]).clamp(-1.0, 1.0);
            echo_left[i] = (1.0 - 0.88 * echo_pan).max(0.0).sqrt();
            echo_right[i] = (1.0 + 0.88 * echo_pan).max(0.0).sqrt();
            echo_cut[i] = partial(echo_hz, rate);
            echo_hz *= 0.81;
        }

        Self {
            rng,
            rate,
            start,
            end: start + (8.0 * rate).round() as i64,
            distance_gain,
            level,
            crack_air,
            body_air,
            left_pan,
            right_pan,
            crack_rate,
            crack,
            body,
            duck,
            echo,
            echo_delay,
            echo_gain,
            echo_left,
            echo_right,
            echo_cut,
            echo_state: [0.0; 8],
            low_cut: partial(82.0, rate),
            deep_cut: partial(31.0, rate),
            body_cut: partial(220.0 + 160.0 * air, rate),
            presence_cut: partial(1800.0f32.min(rate * 0.34), rate),
            high_cut: partial(6200.0f32.min(rate * 0.43), rate),
            echo_feed_cut: partial(3900.0f32.min(rate * 0.32), rate),
            dc_cut: partial(8.0, rate),
            shelter_rate: 1.0 - (-1.0 / (rate * 0.16)).exp(),
            low: 0.0,
            deep: 0.0,
            chest: 0.0,
            mid: 0.0,
            presence: 0.0,
            high: 0.0,
            dc: 0.0,
            echo_feed: 0.0,
            inside: None,
        }
    }

    #[inline]
    fn envelope_at(values: &[f32], sample: i64, frequency: f32, rate: f32) -> f32 {
        if sample < 0 {
            return 0.0;
        }
        let position = sample as f32 * frequency / rate;
        let index = position.floor() as usize;
        if index + 1 >= values.len() {
            return 0.0;
        }
        fade(values[index], values[index + 1], position - index as f32)
    }

    #[inline]
    fn duck_at(&self, frame: i64) -> f32 {
        Self::envelope_at(&self.duck, frame - self.start, THUNDER_ENVELOPE_RATE, self.rate) * self.distance_gain
    }

    fn add(&mut self, out_l: &mut [f32], out_r: &mut [f32], frame: i64, shelter: f32) {
        let first = (self.start - frame).max(0) as usize;
        let end = (self.end - frame).clamp(0, out_l.len() as i64) as usize;
        if first >= end {
            return;
        }
        let mut inside = self.inside.unwrap_or(shelter);
        let echo_len = self.echo.len();
        for i in first..end {
            let sample = frame + i as i64 - self.start;
            if sample < 0 {
                continue;
            }
            let sample_u = sample as usize;
            inside = fade(inside, shelter, self.shelter_rate);
            let noise = 2.0 * self.rng.next_f32() - 1.0;
            self.low += self.low_cut * (noise - self.low);
            self.deep += self.deep_cut * (self.low - self.deep);
            self.mid += self.body_cut * (noise - self.mid);
            self.chest += self.body_cut * (self.mid - self.chest);
            self.presence += self.presence_cut * (noise - self.presence);
            self.high += self.high_cut * (noise - self.high);

            let crack_env = if (sample as f32) < 0.23 * self.rate {
                Self::envelope_at(&self.crack, sample, self.crack_rate, self.rate)
            } else {
                0.0
            };
            let body_env = Self::envelope_at(&self.body, sample, THUNDER_ENVELOPE_RATE, self.rate);
            let crackle = crack_env
                * (0.56 * self.crack_air * (self.high - self.presence)
                    + 0.87 * self.body_air * (self.presence - self.mid)
                    + 0.25 * (self.mid - self.low))
                * (1.0 - 0.68 * inside);
            let pressure = body_env
                * (7.8 * (self.low - self.deep)
                    + 3.2 * (self.chest - self.low)
                    + 0.37 * self.body_air * (self.mid - self.chest))
                * (1.0 - 0.22 * inside);
            let direct = self.level * (4.38 * crackle + 2.23 * pressure);
            self.dc += self.dc_cut * (direct - self.dc);
            let audible = direct - self.dc;

            self.echo_feed += self.echo_feed_cut * (audible - self.echo_feed);
            self.echo[sample_u % echo_len] = self.echo_feed;
            let mut refl_l = 0.0f32;
            let mut refl_r = 0.0f32;
            for j in 0..8 {
                let delay = self.echo_delay[j];
                if sample_u < delay {
                    continue;
                }
                let delayed = self.echo[(sample_u - delay) % echo_len];
                self.echo_state[j] += self.echo_cut[j] * (delayed - self.echo_state[j]);
                let reflected = self.echo_state[j] * self.echo_gain[j];
                refl_l += reflected * self.echo_left[j];
                refl_r += reflected * self.echo_right[j];
            }
            out_l[i] += audible * self.left_pan + refl_l;
            out_r[i] += audible * self.right_pan + refl_r;
        }
        self.inside = Some(inside);
    }
}

/// Instantaneous weather sound controls (all levels clamped to 0..1, `wind_pan` to -1..1).
#[derive(Deserialize, Clone, Copy, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct WeatherAudioState {
    #[serde(default)]
    pub rain: f32,
    #[serde(default)]
    pub wind: f32,
    #[serde(default)]
    pub storm: f32,
    #[serde(default)]
    pub snow: f32,
    /// Listener roof cover: 0 = open ground, 1 = fully under a roof.
    #[serde(default)]
    pub shelter: f32,
    /// Optional explicit eaves drip intensity (None = automatic reservoir from rain * shelter).
    #[serde(default)]
    pub drips: Option<f32>,
    /// Optional explicit downpipe runoff intensity (None = automatic reservoir).
    #[serde(default)]
    pub gutter: Option<f32>,
    /// 0 = summer, 1 = spring, 2 = autumn, 3 = winter.
    #[serde(default)]
    pub season: u8,
    /// Approaching wind direction pan in [-1, +1].
    #[serde(default)]
    pub wind_pan: f32,
    /// Smooth wind-front gust strength in [0, 1].
    #[serde(default)]
    pub gust: f32,
}

impl WeatherAudioState {
    fn clamped(self) -> Self {
        Self {
            rain: self.rain.clamp(0.0, 1.0),
            wind: self.wind.clamp(0.0, 1.0),
            storm: self.storm.clamp(0.0, 1.0),
            snow: self.snow.clamp(0.0, 1.0),
            shelter: self.shelter.clamp(0.0, 1.0),
            drips: self.drips.map(|v| v.clamp(0.0, 1.0)),
            gutter: self.gutter.map(|v| v.clamp(0.0, 1.0)),
            season: self.season.min(3),
            wind_pan: self.wind_pan.clamp(-1.0, 1.0),
            gust: self.gust.clamp(0.0, 1.0),
        }
    }
}

/// Declarative weather audio track specification for `scene.json` / `edit.json`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct WeatherAudioTrack {
    /// Optional preset shortcut: "clear", "fair", "cloudy", "drizzle", "rain", "storm", "snow", "wind", "rain_roof".
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub rain: Option<f32>,
    #[serde(default)]
    pub wind: Option<f32>,
    #[serde(default)]
    pub storm: Option<f32>,
    #[serde(default)]
    pub snow: Option<f32>,
    #[serde(default)]
    pub shelter: Option<f32>,
    #[serde(default)]
    pub drips: Option<f32>,
    #[serde(default)]
    pub gutter: Option<f32>,
    /// Season name ("summer"|"spring"|"autumn"|"winter") or integer 0..3.
    #[serde(default)]
    pub season: Option<u8>,
    #[serde(default)]
    pub wind_pan: Option<f32>,
    #[serde(default)]
    pub gust: Option<f32>,
    /// Scheduled thunder discharges during this track.
    #[serde(default)]
    pub thunder: Vec<ThunderStrike>,
}

impl WeatherAudioTrack {
    pub fn resolve_state(&self) -> WeatherAudioState {
        let mut s = match self.preset.as_deref() {
            Some("clear") => WeatherAudioState { wind: 0.12, ..Default::default() },
            Some("fair") => WeatherAudioState { wind: 0.22, ..Default::default() },
            Some("cloudy") => WeatherAudioState { wind: 0.35, ..Default::default() },
            Some("drizzle") => WeatherAudioState { rain: 0.32, wind: 0.25, ..Default::default() },
            Some("rain") => WeatherAudioState { rain: 0.78, wind: 0.45, ..Default::default() },
            Some("rain_roof") => WeatherAudioState { rain: 0.82, wind: 0.42, shelter: 0.9, ..Default::default() },
            Some("storm") => WeatherAudioState { rain: 0.95, wind: 0.85, storm: 0.9, gust: 0.65, ..Default::default() },
            Some("snow") => WeatherAudioState { snow: 0.85, wind: 0.35, season: 3, ..Default::default() },
            Some("wind") => WeatherAudioState { wind: 0.85, gust: 0.55, season: 2, ..Default::default() },
            _ => WeatherAudioState::default(),
        };
        if let Some(v) = self.rain { s.rain = v; }
        if let Some(v) = self.wind { s.wind = v; }
        if let Some(v) = self.storm { s.storm = v; }
        if let Some(v) = self.snow { s.snow = v; }
        if let Some(v) = self.shelter { s.shelter = v; }
        if self.drips.is_some() { s.drips = self.drips; }
        if self.gutter.is_some() { s.gutter = self.gutter; }
        if let Some(v) = self.season { s.season = v; }
        if let Some(v) = self.wind_pan { s.wind_pan = v; }
        if let Some(v) = self.gust { s.gust = v; }
        s.clamped()
    }
}

/// Stateful stereo 48 kHz procedural weather & thunder synthesizer.
pub struct WeatherMixer {
    rate: f32,
    rng: XorRng,
    bolts: XorRng,
    eddy: Drift,
    flicker: Drift,
    mix: BandMix,
    left: TextureChan,
    right: TextureChan,
    drops: ImpactPool,
    wash: WindWash,
    thunder: Vec<Discharge>,
    scale: f32,
    interval: f32,
    smooth: f32,
    run_on: f32,
    run_off: f32,
    target: WeatherAudioState,
    head: i64,
    remain: usize,
    wet: f32,
    wind: f32,
    storm: f32,
    snow: f32,
    shelter: f32,
    drips: f32,
    gutter: f32,
    canopy: f32,
    dry: f32,
    bare: f32,
    spatter: f32,
    splash: f32,
    pipe: f32,
    leaf: f32,
    front: f32,
    wind_pan: f32,
    gust: f32,
    shower: f32,
    drip: f32,
    trickle: f32,
    brush: f32,
    strength: f32,
}

impl WeatherMixer {
    pub fn new(rate: u32, seed: u32, initial: WeatherAudioState) -> Self {
        let rate_f = rate as f32;
        let mut rng = XorRng::new(seed ^ 0x338f_4711);
        let bolts = XorRng::new(seed ^ 0x1ea8_66b1);
        let eddy = Drift::new(&mut rng, 2.71, rate_f);
        let flicker = Drift::new(&mut rng, 0.27, rate_f);
        let left = TextureChan::new(rate_f, seed ^ 0x4248_f72f, 0.966);
        let right = TextureChan::new(rate_f, seed ^ 0xa2c0_21aa, 1.037);
        let drops = ImpactPool::new(rate_f, seed ^ 0x432f_ec31);
        let wash = WindWash::new(rate_f, seed ^ 0x6a09_e667);
        let scale = (rate_f / 48_000.0).sqrt();
        let interval = CONTROL_FRAMES as f32 / rate_f;
        let smooth = 1.0 - (-interval / 0.16).exp();
        let run_on = 1.0 - (-interval / 0.52).exp();
        let run_off = 1.0 - (-interval / 2.4).exp();
        let shower = rng.next_f32();
        let drip = rng.next_f32();
        let trickle = rng.next_f32();
        let brush = rng.next_f32();
        Self {
            rate: rate_f,
            rng,
            bolts,
            eddy,
            flicker,
            mix: BandMix::default(),
            left,
            right,
            drops,
            wash,
            thunder: Vec::new(),
            scale,
            interval,
            smooth,
            run_on,
            run_off,
            target: initial.clamped(),
            head: 0,
            remain: 0,
            wet: 0.0,
            wind: 0.0,
            storm: 0.0,
            snow: 0.0,
            shelter: 0.0,
            drips: 0.0,
            gutter: 0.0,
            canopy: 0.0,
            dry: 0.0,
            bare: 0.0,
            spatter: 0.0,
            splash: 0.0,
            pipe: 0.0,
            leaf: 0.0,
            front: 0.0,
            wind_pan: 0.0,
            gust: 0.0,
            shower,
            drip,
            trickle,
            brush,
            strength: 0.0,
        }
    }

    pub fn update(&mut self, state: WeatherAudioState) {
        self.target = state.clamped();
    }

    pub fn strike(&mut self, flash: ThunderStrike) {
        if flash.strength > 0.0 && self.thunder.len() < 8 {
            let s = self.bolts.next_u32();
            self.thunder.push(Discharge::new(flash, self.rate, s));
        }
    }

    #[inline]
    fn wait(&mut self) -> f32 {
        -(self.rng.next_f32().max(1e-6)).ln()
    }

    fn control(&mut self) {
        self.wet = fade(self.wet, self.target.rain, self.smooth);
        self.wind = fade(self.wind, self.target.wind, self.smooth);
        self.snow = fade(self.snow, self.target.snow, self.smooth);
        self.storm = fade(self.storm, self.target.storm, self.smooth);
        self.shelter = fade(self.shelter, self.target.shelter, self.smooth);
        let caught = self.wet * self.shelter;
        let eaves = self.target.drips.unwrap_or(caught);
        let downpipe = self.target.gutter.unwrap_or(0.74 * caught * self.wet);
        let drip_rate = if self.target.drips.is_none() && eaves < self.drips { self.run_off } else { self.run_on };
        let gutter_rate = if self.target.gutter.is_none() && downpipe < self.gutter { self.run_off } else { self.run_on };
        self.drips = fade(self.drips, eaves, drip_rate);
        self.gutter = fade(self.gutter, downpipe, gutter_rate);
        let canopy_t = match self.target.season {
            0 => 1.0,
            1 => 0.63,
            _ => 0.17,
        };
        let dry_t = if self.target.season == 2 { 1.0 } else { 0.0 };
        let bare_t = if self.target.season == 3 { 1.0 } else { 0.0 };
        self.canopy = fade(self.canopy, canopy_t, self.smooth);
        self.dry = fade(self.dry, dry_t, self.smooth);
        self.bare = fade(self.bare, bare_t, self.smooth);
        self.gust = self.eddy.next(&mut self.rng);
        let leaves = self.flicker.next(&mut self.rng);
        let target_gust = self.target.gust;
        let front_tau = if target_gust > self.front { 0.34 } else { 0.78 };
        self.front = fade(self.front, target_gust, 1.0 - (-self.interval / front_tau).exp());
        self.wind_pan = fade(self.wind_pan, self.target.wind_pan, 1.0 - (-self.interval / 0.58).exp());

        let breeze = (0.48 + 0.74 * self.gust + 0.24 * leaves) * (self.wind + self.storm * 0.56) * (1.0 - 0.65 * self.shelter);
        let veil = self.wet * (0.86 + 0.21 * leaves) * (1.0 - 0.81 * self.shelter);
        let soft = 1.0 - 0.65 * self.snow;
        self.mix.spray = self.scale
            * (0.139 * veil
                + 0.015 * self.gutter
                + breeze * (0.022 * self.canopy + 0.037 * self.dry * leaves) * soft
                + 0.0014 * self.snow);
        self.mix.rustle = self.scale
            * (0.221 * veil
                + 0.089 * self.gutter
                + 0.046 * caught
                + breeze * (0.036 + 0.109 * self.canopy + 0.147 * self.dry * leaves) * soft
                + 0.004 * self.snow * (1.0 + leaves));
        self.mix.roof = self.scale * (0.29 * veil + 0.273 * caught + 0.218 * self.gutter + 0.26 * breeze);
        self.mix.wind = self.scale * (0.11 * self.wet + 0.232 * caught + breeze * (0.73 + 0.33 * self.storm));
        self.mix.tone = self.scale * breeze * (0.071 + 0.32 * self.bare + 0.27 * self.storm);
        self.left.tune(247.0 + 145.0 * self.gust + self.storm * 184.0);
        self.right.tune(231.0 + 141.0 * self.gust + self.storm * 184.0);
        self.strength = self.wet.sqrt();
        self.spatter = (9.0 * self.strength + 99.0 * self.wet * self.wet) / self.rate;
        self.splash = self.drips * (2.34 + 2.82 * leaves) / self.rate;
        self.pipe = self.gutter * (17.0 + 10.0 * self.gust) / self.rate;
        self.leaf = breeze * (self.dry * (5.0 + 23.0 * leaves) + self.canopy * 2.0) * (1.0 - self.wet) / self.rate;
        self.remain = CONTROL_FRAMES;
    }

    fn ambience(&mut self, l: &mut [f32], r: &mut [f32]) {
        for i in 0..l.len() {
            if self.remain == 0 {
                self.control();
            }
            self.remain -= 1;
            let a = self.left.next(&self.mix);
            let b = self.right.next(&self.mix);
            let mut sl = 0.98 * a + 0.18 * b;
            let mut sr = 0.98 * b + 0.18 * a;

            self.shower -= self.spatter;
            if self.shower <= 0.0 {
                let kind = if self.rng.next_f32() < self.shelter { ImpactKind::Roof } else { ImpactKind::Rain };
                self.drops.tap(kind, 0.39 + 0.61 * self.strength);
                self.shower += self.wait();
            }
            self.drip -= self.splash;
            if self.drip <= 0.0 {
                self.drops.tap(ImpactKind::Eaves, 0.45 + 0.55 * self.drips);
                self.drip += self.wait();
            }
            self.trickle -= self.pipe;
            if self.trickle <= 0.0 {
                self.drops.tap(ImpactKind::Pipe, 0.32 + 0.68 * self.gutter);
                self.trickle += self.wait();
            }
            self.brush -= self.leaf;
            if self.brush <= 0.0 {
                self.drops.tap(ImpactKind::Leaf, 0.62 + 0.38 * self.dry);
                self.brush += self.wait();
            }
            if self.drops.active > 0 {
                self.drops.add_sample(&mut sl, &mut sr);
            }
            if self.front > 0.0001 {
                let wind = self.wash.next() * self.front * (0.22 + 0.12 * self.gust);
                let angle = (self.wind_pan + 1.0) * FRAC_PI_4;
                sl += wind * angle.cos();
                sr += wind * angle.sin();
            }
            l[i] = sl;
            r[i] = sr;
        }
    }

    pub fn render_block(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frame = self.head;
        self.head = frame + l.len() as i64;
        let silent = self.target.rain == 0.0
            && self.target.wind == 0.0
            && self.target.snow == 0.0
            && self.target.storm == 0.0
            && self.target.drips.unwrap_or(0.0) == 0.0
            && self.target.gutter.unwrap_or(0.0) == 0.0
            && self.target.gust == 0.0
            && self.drops.active == 0
            && self.front < 1e-6
            && (self.wet + self.wind + self.storm + self.snow + self.drips + self.gutter) < 1e-6;
        if silent {
            l.fill(0.0);
            r.fill(0.0);
            if self.thunder.is_empty() {
                return;
            }
        } else {
            self.ambience(l, r);
        }
        if !self.thunder.is_empty() {
            for i in 0..l.len() {
                let mut activity = 0.0f32;
                for d in &self.thunder {
                    activity = activity.max(d.duck_at(frame + i as i64));
                }
                let foreground = 1.0 - 0.77 * activity;
                l[i] *= foreground;
                r[i] *= foreground;
            }
        }
        let head = self.head;
        let shelter = self.target.shelter;
        let mut idx = self.thunder.len();
        while idx > 0 {
            idx -= 1;
            if self.thunder[idx].start < head {
                self.thunder[idx].add(l, r, frame, shelter);
            }
            if self.thunder[idx].end <= head {
                self.thunder.swap_remove(idx);
            }
        }
        for i in 0..l.len() {
            l[i] = limit(l[i]);
            r[i] = limit(r[i]);
        }
    }
}

/// Render a static weather track (with optional thunder events) to stereo 48 kHz frames.
pub fn render_track(spec: &WeatherAudioTrack, duration_sec: f32, seed: u32) -> Vec<[f32; 2]> {
    let n = (duration_sec.max(0.05) * SAMPLE_RATE as f32).round() as usize;
    let state = spec.resolve_state();
    let mut mixer = WeatherMixer::new(SAMPLE_RATE, seed, state);
    for &t in &spec.thunder {
        mixer.strike(t);
    }
    let mut out = vec![[0.0f32; 2]; n];
    let block = 512usize;
    let mut lb = vec![0.0f32; block];
    let mut rb = vec![0.0f32; block];
    let mut pos = 0usize;
    while pos < n {
        let len = (n - pos).min(block);
        mixer.render_block(&mut lb[..len], &mut rb[..len]);
        for k in 0..len {
            out[pos + k] = [lb[k], rb[k]];
        }
        pos += len;
    }
    out
}

/// Render a time-varying weather timeline: `sample_state(t_sec)` is queried every 256 samples (~5.3 ms).
pub fn render_timeline<F>(
    duration_sec: f32,
    seed: u32,
    strikes: &[ThunderStrike],
    mut sample_state: F,
) -> Vec<[f32; 2]>
where
    F: FnMut(f32) -> WeatherAudioState,
{
    let n = (duration_sec.max(0.05) * SAMPLE_RATE as f32).round() as usize;
    let mut mixer = WeatherMixer::new(SAMPLE_RATE, seed, sample_state(0.0));
    for &t in strikes {
        mixer.strike(t);
    }
    let mut out = vec![[0.0f32; 2]; n];
    let step = 256usize;
    let mut lb = [0.0f32; 256];
    let mut rb = [0.0f32; 256];
    let mut pos = 0usize;
    while pos < n {
        let len = (n - pos).min(step);
        mixer.update(sample_state(pos as f32 / SAMPLE_RATE as f32));
        mixer.render_block(&mut lb[..len], &mut rb[..len]);
        for k in 0..len {
            out[pos + k] = [lb[k], rb[k]];
        }
        pos += len;
    }
    out
}

/// Weather preset lookup for `lampiao sfx <preset>`. Returns `(description, default_seconds, track)`.
pub fn sfx_preset(name: &str) -> Option<(&'static str, f32, WeatherAudioTrack)> {
    let mk = |preset: &str, thunder: Vec<ThunderStrike>| WeatherAudioTrack {
        preset: Some(preset.into()),
        thunder,
        ..Default::default()
    };
    match name {
        "rain" => Some(("steady outdoor rainfall with droplet impacts (stereo)", 4.0, mk("rain", vec![]))),
        "rain_roof" => Some(("rain heard from under a roof with eaves drips and gutter (stereo)", 4.0, mk("rain_roof", vec![]))),
        "wind" => Some(("gusty autumn wind through foliage (stereo)", 4.0, mk("wind", vec![]))),
        "snow" => Some(("soft winter snowfall and damped breeze (stereo)", 4.0, mk("snow", vec![]))),
        "storm" => Some((
            "heavy rain, gusts, and a rolling thunderclap (stereo)",
            6.0,
            mk("storm", vec![ThunderStrike { at: 0.0, arrival: Some(0.35), distance: 520.0, pan: -0.25, strength: 0.92 }]),
        )),
        "thunder" => Some((
            "mid-distance thunderclap with crackle, rumble, and valley echoes (stereo)",
            6.0,
            WeatherAudioTrack {
                thunder: vec![ThunderStrike { at: 0.0, arrival: Some(0.05), distance: 550.0, pan: 0.0, strength: 0.95 }],
                ..Default::default()
            },
        )),
        "thunder_near" => Some((
            "close lightning strike with sharp crack and deep pressure wave (stereo)",
            5.5,
            WeatherAudioTrack {
                thunder: vec![ThunderStrike { at: 0.0, arrival: Some(0.03), distance: 140.0, pan: 0.15, strength: 1.0 }],
                ..Default::default()
            },
        )),
        "thunder_far" => Some((
            "distant thunder rolling across a valley (stereo)",
            7.0,
            WeatherAudioTrack {
                thunder: vec![ThunderStrike { at: 0.0, arrival: Some(0.08), distance: 1850.0, pan: -0.35, strength: 0.9 }],
                ..Default::default()
            },
        )),
        _ => None,
    }
}

pub const WEATHER_SFX_NAMES: &[&str] = &[
    "rain", "rain_roof", "wind", "snow", "storm", "thunder", "thunder_near", "thunder_far",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let spec = WeatherAudioTrack {
            preset: Some("storm".into()),
            thunder: vec![ThunderStrike { at: 0.0, arrival: Some(0.1), distance: 400.0, pan: -0.4, strength: 0.9 }],
            ..Default::default()
        };
        let a = render_track(&spec, 1.5, 42);
        let b = render_track(&spec, 1.5, 42);
        let c = render_track(&spec, 1.5, 43);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|s| s[0].is_finite() && s[1].is_finite() && s[0].abs() < 1.0 && s[1].abs() < 1.0));
        let rms: f32 = (a.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum::<f32>() / (2.0 * a.len() as f32)).sqrt();
        assert!(rms > 0.01, "expected audible storm signal, got rms={rms}");
    }

    #[test]
    fn silent_when_zero_weather() {
        let spec = WeatherAudioTrack::default();
        let a = render_track(&spec, 0.25, 1);
        assert!(a.iter().all(|s| s[0] == 0.0 && s[1] == 0.0));
    }

    #[test]
    fn shelter_damps_high_frequency_rain_spray() {
        let open = render_track(&WeatherAudioTrack { rain: Some(0.9), ..Default::default() }, 1.0, 7);
        let roof = render_track(&WeatherAudioTrack { rain: Some(0.9), shelter: Some(1.0), drips: Some(0.0), gutter: Some(0.0), ..Default::default() }, 1.0, 7);
        // Mean absolute sample-to-sample difference proxies high-frequency energy.
        let hf = |v: &[[f32; 2]]| v.windows(2).map(|w| (w[1][0] - w[0][0]).abs()).sum::<f32>() / v.len() as f32;
        assert!(hf(&roof) < hf(&open) * 0.7, "shelter should soften rain spray: roof={} open={}", hf(&roof), hf(&open));
    }

    #[test]
    fn thunder_delay_and_distance_absorption() {
        let near = render_track(&WeatherAudioTrack {
            thunder: vec![ThunderStrike { at: 0.0, arrival: Some(0.02), distance: 120.0, pan: 0.0, strength: 1.0 }],
            ..Default::default()
        }, 1.0, 9);
        let far = render_track(&WeatherAudioTrack {
            thunder: vec![ThunderStrike { at: 0.0, arrival: None, distance: 343.0, pan: 0.0, strength: 1.0 }],
            ..Default::default()
        }, 1.5, 9);
        // At 343 m, arrival is 1.0 s -> first 0.95 s must be silent.
        let pre = &far[..(0.95 * SAMPLE_RATE as f32) as usize];
        assert!(pre.iter().all(|s| s[0] == 0.0 && s[1] == 0.0), "thunder arrived before speed-of-sound delay");
        let post_peak = far[(1.0 * SAMPLE_RATE as f32) as usize..].iter().fold(0.0f32, |m, s| m.max(s[0].abs()));
        let near_peak = near.iter().fold(0.0f32, |m, s| m.max(s[0].abs()));
        assert!(post_peak > 0.02, "distant thunder should be audible after arrival: {post_peak}");
        assert!(near_peak > post_peak, "near thunder should be louder than far thunder");
    }
}
