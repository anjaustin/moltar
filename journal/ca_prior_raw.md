# Can a memory dispute an observation without influencing it?

**Experiment brief · 19 December 2026.** [Tripp Josserand-Austin's article](https://entropywalker.substack.com/p/the-prior-should-be-a-voice-not-a) proposes separating an evidence reader from a temporal model, detecting disagreement and reducing reliance on the model when they conflict. The [previous experiment](ca_changes_synth.md) identified one change as both a signal to a neighbor and a change of local memory. Can one uniform rule support the separation the article describes?

**What counts as evidence?** Use two independent choices of launch time. Specify a property of those launches before scoring the machine. A constant detector could be perfectly isolated. Require the full truth table, a fixed observation site and tick, and the same input encoding for every stored expectation. Change the expectation while holding the inputs fixed. Also put that same bit upstream as a deliberately faulty control.

**What counts as a prior?** A bit set by an experimenter is a useful intervention. A stronger test obtains it from a previous input, carries it across an idle interval and produces a prediction before the next input. No packet labels, hidden switch values or computed answers may choose a launch. Account for any special initialization and for the distinction between enrollment and subsequent operation.

**Where does disagreement occur?** Require an ordinary downstream site to fire on disagreement, and a further stored change even when every detector is removed. Compare with an intervention that prevents the write while preserving the observation and the disagreement.

**Does this help?** An accurate observation, a reliable disagreement signal and a useful response to that signal are separate claims. Repeat the same evidence after a switch. Check the prediction after every repetition, including an entire period of any recorder. Compare to holding the first observation and simply retaining the most recent one. Include a case where yesterday's observation is a bad guide to tomorrow's. A clocked detector can be isolated from memory and still misread its input.

This is a model experiment. No hardware tests, claims about language models or estimates of silicon resources are required.
