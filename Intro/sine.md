Exactly. A real sound wave—especially speech or singing—is **not generally a sine wave**. And this is where “frequency = 20 Hz” needs a little more care.

Think of the microphone recording someone's voice. It gives you a pressure signal:

[
p(t)
]

and that signal can be wildly complicated:

```text
pressure
  ↑
  |    /\      /\/\       ___
  |   /  \_/\_/    \__/\_/   \__
  |__/                         \___
  +--------------------------------→ time
```

There may be no single obvious period.

### So what does “20 Hz” mean?

For a **perfectly periodic** signal, it's straightforward:

> 20 Hz means the waveform repeats itself 20 times per second.

But for a complicated signal, we usually mean that it contains a **20-Hz oscillatory component**.

The mathematical tool for discovering those components is the **Fourier transform**.

You can think of Fourier analysis as asking:

> “If I were allowed to construct this crazy waveform by adding sine waves together, what frequencies would I need?”

For example, a sound might look like

[
x(t)
====

0.8\sin(2\pi 200t)
+
0.4\sin(2\pi 400t)
+
0.2\sin(2\pi 600t)
+\cdots
]

The actual waveform isn't sinusoidal, but it contains components at 200 Hz, 400 Hz, 600 Hz, etc.

genui{"physics_waves_optics_oscillations_earth_learning_block":{"type_id":"PERIOD_FREQUENCY_RELATION"}}

### And now singing gets really interesting

Suppose someone sings an **A4**.

Its fundamental frequency is about

[
f_0=440\text{ Hz}.
]

That doesn't mean their vocal waveform is a beautiful 440-Hz sine wave.

Instead, approximately:

[
\text{voice}
============

\text{440 Hz}
+
\text{880 Hz}
+
\text{1320 Hz}
+
\text{1760 Hz}
+\cdots
]

These are called **harmonics**.

The 440 Hz component is the **fundamental**, and it largely determines the perceived pitch. The relative strength of the harmonics is a major part of what makes the same note sound different on a piano, violin, or human voice.

So when someone says:

> “The singer is singing at 440 Hz,”

they usually mean:

> “The periodic structure of the voice has a fundamental repetition rate of approximately 440 times per second.”

And that's a subtle but important distinction from saying that the entire waveform is a 440-Hz sine wave.

---

### What about a spoken sentence?

That's even more interesting.

Speech is **not stationary**. The fundamental frequency changes continuously:

```text
frequency
  ↑
300|       /\        /\
   |  /\  /  \__/\__/  \
150|_/  \/             \____
   +--------------------------→ time
```

So instead of saying:

> “This entire sentence has frequency 150 Hz,”

we might say:

> “At this particular moment, the speaker's fundamental frequency is about 150 Hz.”

We can analyze the recording in short windows—say 20–40 milliseconds—and calculate a **time-varying spectrum**. That's essentially what a **spectrogram** does.

And this connects beautifully to what you were asking about geometry earlier: **frequency isn't necessarily a property of the whole signal. It can be a local property of an oscillatory pattern within the signal.**

If you'd like, we can next take an **actual complicated waveform** and mathematically decompose it into its frequencies with Python. That's probably the most illuminating way to make Fourier analysis click.
