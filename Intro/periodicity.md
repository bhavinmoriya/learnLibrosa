Yes — **70 Hz, 100 Hz, 120 Hz is absolutely possible** in a general sound. The “100, 200, 300…” pattern is **not a universal property of Fourier decomposition**.

The integer-multiple pattern appears when the sound is **periodic**.

Here's the key mathematical reason.

Suppose a sound repeats after a time (T). Then

[
x(t+T)=x(t).
]

Now consider a sinusoid

[
\sin(2\pi f t).
]

For it to also repeat after exactly (T), we need

[
\sin(2\pi f(t+T))=\sin(2\pi ft).
]

That requires

[
2\pi fT = 2\pi k
]

for some integer (k). Therefore

[
f=\frac{k}{T}.
]

And since

[
f_0=\frac1T,
]

we get

[
\boxed{f=kf_0,\qquad k=1,2,3,\ldots}
]

**That's where the integer multiples come from.** They're forced by the requirement that all the components have the same overall period.

For example, if

[
T=0.01\text{ s},
]

then

[
f_0=100\text{ Hz}.
]

So the possible harmonic frequencies are

[
100,\ 200,\ 300,\ 400,\ldots
]

because all of those complete an integer number of cycles during the 10 ms period.

---

### Now your example: 70, 100, 120 Hz

Suppose

[
x(t)
====

\sin(2\pi70t)
+\sin(2\pi100t)
+\sin(2\pi120t).
]

That's perfectly legitimate. But there's a catch:

**this particular combination is not periodic with a 1/70-second, 1/100-second, or 1/120-second period.**

In fact, because these frequencies are integer multiples of 10,

[
70=7(10),\qquad100=10(10),\qquad120=12(10),
]

there *is* a common fundamental:

[
f_0=10\text{ Hz}.
]

So they're actually

[
7f_0,\quad10f_0,\quad12f_0.
]

The waveform repeats every

[
T=\frac1{10}=0.1\text{ s}.
]

So even your 70, 100, 120 example secretly has the integer-multiple structure.

But if you had

[
70,\quad100,\quad121\text{ Hz},
]

then the situation is different. There is no common positive fundamental frequency (f_0) such that all three are integer multiples of it. The resulting waveform is **not periodic**.

---

And this gives us a very important distinction:

**Periodic sound:**

[
\boxed{\text{frequencies are integer multiples of a fundamental}}
]

**Arbitrary/non-periodic sound:**

[
\boxed{\text{there is no reason for frequencies to be integer multiples}}
]

That's why a **musical note** tends to have a fundamental plus harmonics, while things like **speech transients, applause, footsteps, and noise** can have much more complicated spectra.

And there's an even deeper question hiding here: **why is a human singing voice approximately periodic in the first place?** The answer comes from the vocal cords acting roughly like a nonlinear oscillator. That is the physical reason the harmonic structure appears.
