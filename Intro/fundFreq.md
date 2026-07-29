Not quite. **The fundamental is not defined as “the frequency with the maximum amplitude.”** That's an important distinction.

The **fundamental frequency** is the **lowest frequency of the periodic structure of the sound**. In a harmonic sound, the other strong frequencies occur at integer multiples of it.

For example, suppose Fourier decomposition gives you:

[
100,\quad 200,\quad 300,\quad 400,\quad 500\text{ Hz}.
]

Then the fundamental is

[
\boxed{100\text{ Hz}}
]

even if the 200-Hz component happens to have the largest amplitude.

For example:

[
x(t)
====

0.5\sin(2\pi100t)
+
1.0\sin(2\pi200t)
+
0.3\sin(2\pi300t).
]

Here **200 Hz has the largest amplitude**, but **100 Hz is the fundamental**.

Why? Because 100 Hz is the base repetition rate:

[
200=2(100),\qquad
300=3(100).
]

So the complete waveform repeats every

[
T=\frac{1}{100}=10\text{ ms}.
]

The 200-Hz and 300-Hz components are harmonics of that fundamental.

genui{"physics_waves_optics_oscillations_earth_learning_block":{"type_id":"ANGULAR_FREQUENCY_RELATION"}}

### But there's an important wrinkle

Sometimes the fundamental frequency **isn't visible as the largest Fourier peak**, or even isn't very strong.

Imagine:

```text
frequency
  |
  |        █████████  200 Hz
  |   █    █
  |   █    █     ███  300 Hz
  |   █    █     ███
  +-------------------------
      100   200   300
```

The 200-Hz component is strongest, but if the frequencies are

[
100,\ 200,\ 300,\ 400,\ldots
]

then the fundamental is still **100 Hz**.

This is especially relevant for human voices. The fundamental may be relatively weak, while its harmonics are very strong. Your ear can nevertheless perceive the pitch corresponding to the missing or weak fundamental. This phenomenon is called the **missing fundamental**.

So I'd remember it this way:

> **Fundamental = the lowest frequency that establishes the periodic repetition.**
> **Amplitude = how strong that frequency component is.**

Those are two different concepts.

And this gives us a very nice practical question: **if I hand you a Fourier spectrum, how do you algorithmically determine the fundamental frequency?** That's actually a little more subtle than simply finding the leftmost peak.
