# AION · How many journeys fit inside one arrival?

Jacobi counts the integer quaternions of squared norm N. Write this shell as S(N). Counting every sign and order gives

$$
r_4(N)=8\sum_{d\mid N,\ 4\nmid d}d.
$$

For [Living Tendrils](LIVING_TENDRILS.md), ask a second question. If two successive frames give the same quaternion endpoint, how many different actions can an observer still see?

## The two observers

Take a in S(m), b in S(n). Apply b first and a second, each divided by its length. In the repository's Cayley–Dickson convention, an octonion is a pair of quaternions. Left multiplication by (a,0) takes (x,y) to (ax,ya). Thus the entire two-frame operator is

$$
L_{a/\sqrt m}L_{b/\sqrt n}(x,y)
=\frac{1}{\sqrt{mn}}((ab)x,y(ba)).
$$

The first observer sees ab. The complementary observer sees ba. Together the images of (1,0) and (0,1) determine the operator within this family. Collapsing the stack to a single left multiplication loses exactly the second-block difference y(ba−ab) divided by the common scale.

## Counting the invisible choices

Assume positive coprime m,n. For ab=cd with the same ordered norms, the rational quaternion u satisfies

$$
u=a^{-1}c=b d^{-1}=\bar a c/m=b\bar d/n.
$$

Each coordinate denominator divides both norms. Hence u is integral and has norm one. Conversely every one of the eight signed basis units gives a distinct pair (au, u⁻¹b) above ab. Jacobi's divisor sum divided by eight is multiplicative at coprime arguments, since the divisor condition at 2 affects at most one factor. Thus there are exactly r₄(mn) occupied endpoints, the entire shell.

The reverse product changes to u⁻¹(ba)u. These conjugations flip pairs of imaginary signs. An orbit has size one for real ba, two for one nonzero imaginary coordinate, four otherwise.

Let N=mn, s be the number of real shell points (two for squares and zero otherwise), and r₂ count ordered signed two-square representations. There are t=3(r₂(N)−s) points with exactly one nonzero imaginary coordinate. Reversing the factor order also gives uniform eightfold coverage. Since orbit size is constant within each endpoint fiber, the number of distinct full operators is

$$
s+2t+4(r_4(N)-s-t)=4r_4(N)-6r_2(N)+3s.
$$

This is an elementary derivation for this fixed observer convention. No novelty or Lean verification is claimed.

## Seven meets fifteen

7 = 4+1+1+1 and 15 = 9+4+1+1. Jacobi gives 64 and 192 points. Their 12,288 histories reach 1,536 endpoints. A sum of two squares divisible by three has both coordinates divisible by three, so nine would divide 105. Impossible. Every endpoint therefore supports four distinct operators, 6,144 altogether.

**Boundary checks.** At (1,1) two endpoints give one operator each and six give two each. At (2,2) coprimality fails and six endpoints even support six operators each. Never extrapolate the four-way split to every shell.

Run `python -m aionq.hb0.jacobi` and `python -m unittest discover -s tests -p test_jacobi.py`. The [integer probe](../src/aionq/hb0/jacobi.py) enumerates small shells. The [tests](../tests/test_jacobi.py) also compare both predicted images with the existing floating-point frame action on all 12,288 histories.

This constructs a memory discriminator. A pair of quaternion registers can reproduce both blocks exactly. The example alone establishes neither octonion necessity nor a learned advantage.

[Round II · Which internal probes recover a journey?](JACOBI_PATHS.md)
