# A pulse that changes its own route

**CPU model result, December 19, 2026.** A fixed local rule expressible in the Moto AIE's measured arithmetic can increment a binary word while selecting an output port from the word itself. A pulse encountering a one clears it and travels toward the next bit. At the first zero it writes a one and turns north. The turn identifies the bit position where the carry stopped. The rewritten row controls the next pulse.

The reference passed all 64 relevant local inputs and all 256 eight-bit increments, including overflow. All 2,048 intermediate words matched. Starting from zero, 16 consecutive identical pulses selected ports `0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4` in injection order. Travel time varies, so the ports can fire concurrently or out of order.

[Local rule and proof](ca_routing_reflect.md) · [Test cases and reproducible CPU replay](ca_routing_raw.md)

## Next distinction to test

**Follow-up:** [The programmable grid](ca_program_synth.md) tests persistent function choice, restoration and order sensitivity, with a connected arithmetic construction.

Attach two different operations to two exits. Let different input histories write the switch positions, remove the earlier signals, and inject an identical probe. Compare the selected operation and output. Swap only the stored positions between runs and verify that the choice follows them. Freeze the switches as a control.

That experiment would test persistent selection of behavior. A further learning claim would need a task, a feedback rule and a measured improvement on unseen inputs over a fixed or shuffled routing baseline. Physical scaling remains subject to area, propagation time, collision handling and the cost of moving state. The present AIE client would need a host round trip between ticks; the experiment above ran entirely on the CPU.
