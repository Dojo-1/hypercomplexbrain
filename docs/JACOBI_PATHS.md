# AION · Where does the journey hide?

[Round I](JACOBI_TENDRILS.md) identified two blocks of the endpoint operator. Now let the observer interrupt the journey. Can two histories agree on **every** final input and disagree on the same intervention halfway through?

## Two paths, one arrival

Read quaternion coordinates in the order (1,i,j,k). Apply the rightmost frame first. Divide each frame by its length. Below we keep the common denominator √30 implicit.

| Path | Outer | Middle | Inner |
|---|---|---|---|
| A | j−k | i−j+k | −2j+k |
| B | j+k | i+j−k | −j−2k |

Both have ordered norms (2,3,5). Their forward products are (−1,−3,−4,2) and their reverse products are (1,−3,−4,2). By the two-block identity, every passive octonion input gives identical output across the two paths. Appending another operator after arrival cannot separate them.

Insert i between outer and middle and read the first block on input 1. Both give (−3,1,2,4). Insert j instead. A gives (2,−4,3,1) and B gives its negative. After normalization their separation is 2, the diameter of the unit sphere. The hidden distinction can be maximal.

## Two probes suffice at any finite depth

Fix positive ordered squared norms m₁,…,mₖ, k ≥ 1. Let P be the forward product and write P = AB at any internal cut. The measured first-block response to insertion u is AuB. Right division by the known P yields

$$
(AuB)P^{-1}=AuA^{-1}.
$$

If two paths agree for i and j, the ratio of their corresponding prefixes commutes with both i and j. Such a quaternion is real. The prescribed norms give equal prefix lengths, so each prefix is fixed up to sign. Consecutive prefix quotients recover the factors up to signs whose product is positive, since the total product agrees. Conversely these sign flips preserve every reading. The reverse block is redundant for this proof.

Each orbit has exactly 2^(k−1) members since every factor is nonzero. Therefore the exact number of joint records is

$$
D(m_1,\ldots,m_k)=2^{1-k}\prod_{s=1}^k r_4(m_s).
$$

No coprimality assumption is needed. This is a fixed-coordinate, exact arithmetic statement. It assumes repeatable access to every cut, with a fresh copy for each insertion. It gives no reconstruction guarantee from noisy or freely changing frames.

## Exact census

| Ordered norms | Histories | Both endpoint blocks | Plus i at each cut | Plus i and j |
|---|---:|---:|---:|---:|
| 3, 5, 7 | 98,304 | 24,576 | 24,576 | 24,576 |
| 2, 3, 5 | 36,864 | 8,448 | 8,960 | 9,216 |
| 5, 5, 5 | 110,592 | 14,256 | 23,488 | 27,648 |

The first row is a control against assuming every extra observation helps. The witness rules out a universal guarantee for i alone with both passive blocks. Other probe designs may have different costs.

Run `python -m aionq.hb0.jacobi_paths` for the [exact census](../src/aionq/hb0/jacobi_paths.py). The [tests](../tests/test_jacobi_paths.py) cross-check the witness with normalized Living Tendril actions. Passive counts aggregate identical signatures after every stage. Active enumeration retains one representative per sign orbit and grows exponentially.

The operational lesson is about compression. Two quaternion registers suffice for passive transport. If a Tendril must later respond to a change inside its history, those registers can lose information it needs. A stored quaternion path also suffices. This gives a controlled memory task, without implying octonion superiority or learned competence.
