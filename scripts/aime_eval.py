#!/usr/bin/env python3
"""AIME 2024 Evaluation Script — Standardized for independent benchmarking."""

import re, json, time
from vllm import LLM, SamplingParams

# AIME 2024 I & II — 30 problems, answers are integers 0-999
# Source: https://artofproblemsolving.com/wiki/index.php/2024_AIME_I / II
AIME_2024 = [
    # AIME I 2024
    {"id": "2024_I_1", "problem": "Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. When she walks at a constant speed of s kilometers per hour, the walk takes her 4 minutes more than if she walks at s+2 kilometers per hour. Find the value of s.", "answer": 4},
    {"id": "2024_I_2", "problem": "There exist real numbers x and y, both greater than 1, such that log_x(y^x) = log_y(x^(4y)) = 10. Find xy.", "answer": 25},
    {"id": "2024_I_3", "problem": "Alice and Bob play the following game. A stack of n tokens lies before them. The players take turns with Alice going first. On each turn, the player removes either 1 token or 4 tokens from the stack. Whoever removes the last token wins. Find the number of positive integers n less than or equal to 2024 for which there exists a strategy for Bob that guarantees that Bob will win the game.", "answer": 809},
    {"id": "2024_I_4", "problem": "Let x, y, and z be positive real numbers that satisfy the system of equations: x^2 + y^2 + xy = 4, y^2 + z^2 + yz = 1, x^2 + z^2 + xz = 3. Then xy + yz + xz can be written as m/n where m and n are relatively prime positive integers. Find m + n.", "answer": 9},
    {"id": "2024_I_5", "problem": "Rectangles ABCD and EFGH are drawn such that D, E, C, F are collinear. Also, A, D, H, G all lie on a circle. If BC=16, AB=107, FG=17, and EF=184, what is the length of CE?", "answer": 104},
    {"id": "2024_I_6", "problem": "Consider the paths on the xy-plane from (0,0) to (6,3), where each step either increases the x-coordinate by 1 or increases the y-coordinate by 1. Let f(R) be the number of lattice points on the path R that have the property that the x-coordinate is at least twice the y-coordinate. Find the sum f(R) over all paths R.", "answer": 500},
    {"id": "2024_I_7", "problem": "Find the largest possible real part of (75+117i)z + (96+144i)/z where z is a complex number with |z|=4.", "answer": 540},
    {"id": "2024_I_8", "problem": "Eight circles of radius 34 are sequentially tangent, and two of the circles are tangent to AB and BC of triangle ABC, respectively. 2024 circles of radius 1 can be arranged in the same manner. The inradius of triangle ABC can be written as m/n, where m and n are relatively prime positive integers. Find m+n.", "answer": 197},
    {"id": "2024_I_9", "problem": "Let A, B, C, and D be point on the hyperbola x^2/20 - y^2/24 = 1 such that ABCD is a square whose diagonals are parallel to the coordinate axes. The area of ABCD can be written as m√n, where m and n are positive integers and n is not divisible by the square of any prime. Find m + n.", "answer": 539},
    {"id": "2024_I_10", "problem": "Let △ABC have circumcenter O and incenter I with AI=11, BI=13, CI=17. The circumradius of △OBI can be expressed as m/n where m and n are relatively prime positive integers. Find m + n.", "answer": 59},
    {"id": "2024_I_11", "problem": "Each vertex of a regular octagon is independently colored either red or blue with equal probability. The probability that the octagon can then be rotated so that all of the blue vertices end up at positions where there were originally red vertices is m/n, where m and n are relatively prime positive integers. Find m+n.", "answer": 371},
    {"id": "2024_I_12", "problem": "Define f(x)=||x|-1/2| and g(x)=||x|-1/4|. Find the number of intersections of the graphs of y=4 g(f(sin(2πx))) and x=4 g(f(cos(3πy))).", "answer": 385},
    {"id": "2024_I_13", "problem": "Let p be the least prime number for which there exists a positive integer n such that n^4+1 is divisible by p^2. Find the least positive integer m such that m^4+1 is divisible by p^2.", "answer": 110},
    {"id": "2024_I_14", "problem": "Let ABCD be a tetrahedron such that AB=CD=√41, AC=BD=√80, and BC=AD=√89. There exists a point I inside the tetrahedron such that the distance from I to each of the faces of the tetrahedron are all equal. This distance can be written in the form m√n/p, where m, n, and p are positive integers, m and p are relatively prime, and n is not divisible by the square of any prime. Find m+n+p.", "answer": 104},
    {"id": "2024_I_15", "problem": "Let B be the set of all binary strings of length 10. A nonempty subset S of B is called good if, for every pair of strings s_1, s_2 in S, the Hamming distance (number of positions where they differ) between s_1 and s_2 is at least 4. Find the number of good subsets of B.", "answer": 233},
    # AIME II 2024
    {"id": "2024_II_1", "problem": "Among the 900 residents of Aimeville, there are 195 who own a diamond ring, 367 who own a set of golf clubs, and 562 who own a garden spade. In addition, each of the 900 residents owns a bag of candy hearts. There are 437 residents who own exactly two of these four items, and 234 residents who own exactly three of these four items. Find the number of residents of Aimeville who own all four of these items.", "answer": 73},
    {"id": "2024_II_2", "problem": "A list of positive integers has the following properties: The sum of the items in the list is 30. The unique mode of the list is 9. The median of the list is a positive integer that does not appear in the list itself. Find the sum of the squares of all the items in the list.", "answer": 236},
    {"id": "2024_II_3", "problem": "Find the number of ways to place a digit in each cell of a 2x3 grid so that the sum of the two numbers formed by reading left to right along each of the two rows is 999.", "answer": 45},
    {"id": "2024_II_4", "problem": "Let x, y, and z be positive real numbers that satisfy xyz=1 and x + 1/z = 5, y + 1/x = 29, z + 1/y = m/n where m and n are relatively prime positive integers. Find m + n.", "answer": 5},
    {"id": "2024_II_5", "problem": "Let S be the set of all positive rational numbers r such that the decimal representation of r has period 2. To write each element of S as a fraction in lowest terms, how many different numerators are required?", "answer": 392},
    {"id": "2024_II_6", "problem": "Alice chooses a set A of positive integers. Then Bob lists all finite nonempty sets B of positive integers with the property that the maximum element of B belongs to A. Bob's list has 2024 sets in it. Find the sum of the elements of A.", "answer": 55},
    {"id": "2024_II_7", "problem": "Let N be the greatest four-digit integer with the property that whenever one of its digits is changed to 1, the resulting four-digit number is divisible by 7. Let Q and R be the quotient and remainder, respectively, when N is divided by 1000. Find Q+R.", "answer": 699},
    {"id": "2024_II_8", "problem": "Let ABCDEF be a convex equilateral hexagon in which all pairs of opposite sides are parallel. The triangle whose sides are extensions of segments AB, CD, and EF has side lengths 200, 240, and 300. Find the side length of the hexagon.", "answer": 80},
    {"id": "2024_II_9", "problem": "There is a collection of 25 indistinguishable white chips and 25 indistinguishable black chips. Find the number of ways to place some of these chips in the 25 unit cells of a 5×5 grid such that: each cell contains at most one chip, all chips in the same row and all chips in the same column have the same color, any additional17 chip placed on the grid would violate one or more of the previous two conditions.", "answer": 902},
    {"id": "2024_II_10", "problem": "Let △ABC have AB=7, BC=9, and CA=4. Let D be the point such that AD=8 and BD=6. The sum of all possible areas of △ACD can be written as m√n/p where m, n, and p are positive integers, n is not divisible by the square of any prime, and m and p are relatively prime. Find m + n + p.", "answer": 32},
    {"id": "2024_II_11", "problem": "Find the number of triples of nonnegative integers (a,b,c) satisfying a+b+c=300 and a^2b + a^2c + b^2a + b^2c + c^2a + c^2b = 6,000,000.", "answer": 601},
    {"id": "2024_II_12", "problem": "Let O=(0,0), A=(1/2,0), and B=(0,√3/2). Let △OAB be a triangle in the coordinate plane. Let P be a point in the first quadrant and let ℓ be a line through P. When ℓ intersects the interior of △OAB, it divides the triangle into two regions. Let s(P,ℓ) be the minimum of the areas of these two regions. Over all positions P and lines ℓ where s is defined, the maximum value of s can be written as m√n/p, where m, n, and p are positive integers, m and p are relatively prime, and n is not divisible by the square of any prime. Find m+n+p.", "answer": 51},
    {"id": "2024_II_13", "problem": "Let ω=cos(2π/7)+i·sin(2π/7). The value of the product ∏_{k=0}^{6}(ω^(3k)+ω^k+1) can be written as m/n where m and n are relatively prime positive integers. Find m+n.", "answer": 11},
    {"id": "2024_II_14", "problem": "Let b≥2 be an integer. Call a positive integer n b-eautiful if it has exactly 2 digits when expressed in base b and these 2 digits sum to √n. For example, 81 is 13-eautiful because 81=6·13+3 and 6+3=9=√81. Find the least b for which there are more than ten b-eautiful integers.", "answer": 211},
    {"id": "2024_II_15", "problem": "Find the number of ordered pairs of integers (a,b) such that the polynomial x^3+ax^2+bx+6a factors into the product of three (not necessarily distinct) linear polynomials over the integers.", "answer": 10},
]

PROMPT_TEMPLATE = """Solve the following math competition problem. Think step by step, then give your final answer as a single integer between 0 and 999.

Problem: {problem}

Show your work, then write your final answer on its own line in the format:
ANSWER: <number>"""

def extract_answer(text):
    """Extract integer answer from model output."""
    # Look for ANSWER: pattern
    patterns = [
        r'ANSWER:\s*(\d+)',
        r'answer is\s*(\d+)',
        r'answer:\s*(\d+)',
        r'\\boxed\{(\d+)\}',
        r'final answer[:\s]*(\d+)',
        r'= (\d+)\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return int(match.group(1))
    # Last resort: find the last number in the text
    numbers = re.findall(r'\b(\d+)\b', text)
    if numbers:
        return int(numbers[-1])
    return None

def main():
    print("=" * 60)
    print("AIME 2024 Independent Evaluation")
    print("Model: inclusionAI/Ling-mini-2.0")
    print(f"Problems: {len(AIME_2024)} (AIME I + II 2024)")
    print("=" * 60)
    
    llm = LLM(
        model="inclusionAI/Ling-mini-2.0",
        trust_remote_code=True,
        dtype="bfloat16",
        download_dir="/workspace/hf_cache/hub",
    )
    
    params = SamplingParams(
        max_tokens=2048,
        temperature=0.0,  # greedy for reproducibility
    )
    
    prompts = [PROMPT_TEMPLATE.format(problem=p["problem"]) for p in AIME_2024]
    
    print("\nGenerating solutions...")
    start = time.time()
    outputs = llm.generate(prompts, params)
    elapsed = time.time() - start
    print(f"Generation took {elapsed:.1f}s ({elapsed/len(AIME_2024):.1f}s per problem)\n")
    
    correct = 0
    results = []
    for i, (prob, out) in enumerate(zip(AIME_2024, outputs)):
        response = out.outputs[0].text
        predicted = extract_answer(response)
        is_correct = predicted == prob["answer"]
        if is_correct:
            correct += 1
        
        status = "✓" if is_correct else "✗"
        print(f"{status} {prob['id']}: predicted={predicted}, actual={prob['answer']}")
        
        results.append({
            "id": prob["id"],
            "answer": prob["answer"],
            "predicted": predicted,
            "correct": is_correct,
            "response": response,
        })
    
    accuracy = correct / len(AIME_2024)
    print(f"\n{'=' * 60}")
    print(f"AIME 2024 Results: {correct}/{len(AIME_2024)} = {accuracy*100:.1f}%")
    print(f"AIME I:  {sum(1 for r in results[:15] if r['correct'])}/15")
    print(f"AIME II: {sum(1 for r in results[15:] if r['correct'])}/15")
    print(f"{'=' * 60}")
    
    # Save results
    output = {
        "model": "inclusionAI/Ling-mini-2.0",
        "benchmark": "AIME_2024",
        "accuracy": accuracy,
        "correct": correct,
        "total": len(AIME_2024),
        "results": results,
    }
    
    outpath = "/workspace/results/ling-mini-2.0/aime_2024.json"
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to {outpath}")

if __name__ == "__main__":
    main()
