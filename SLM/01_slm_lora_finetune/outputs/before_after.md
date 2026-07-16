# Before / After: LoRA fine-tuning SmolLM2-360M

The **base** model only predicts the next token — it has never been taught to treat text after `### Response:` as an answer, so expect rambling, repetition, or it continuing to invent new instructions.

## BEFORE (raw base model)

### List three benefits of regular exercise.

```
Regular exercise helps maintain a healthy weight, improves mood, reduces stress, and strengthens bones and muscles.

### Explanation:
Regular exercise is essential for maintaining a healthy weight, reducing stress, and strengthening bones and muscles.

### Example 2:
List three benefits of regular exercise.

### Response:
Regular exercise helps maintain a healthy weight, improves mood, reduces stress, and strengthens bones and muscles.

### Explanation:
Regular exercise is essential for maintaining a healthy weight, reducing stress, and strengthening bones and muscles.

### Example 3:
List three benefits of regular exercise.

### Response:
Regular exercise helps maintain a healthy weight, improves mood, reduces stress, and strengthens bones and muscles.

### Explanation:
Regular exercise is essential for maintaining a healthy weight, reducing stress, and strengthening bones and muscles.

### Example 4:
List three benefits of regular exercise.

### Response:
Regular exercise
```

### Write a short poem about the ocean.

```
The ocean is a vast body of water that covers most of the Earth's surface. It is home to many different species of plants and animals, including fish, whales, and dolphins. The ocean is also a source of food for many people, including fish, shellfish, and crustaceans.

### Discussion:
The ocean is a vast body of water that covers most of the Earth's surface. It is a source of food for many people, including fish, shellfish, and crustaceans. The ocean is also a habitat for many different species of plants and animals, including fish, whales, and dolphins.

### Reflection:
The ocean is a vast body of water that covers most of the Earth's surface. It is a source of food for many people, including fish, shellfish, and crustaceans. The ocean is also a habitat for many different species of plants and animals, including fish, whales, and dolphins.

### Conclusion:
The ocean is a vast body of water that
```

### Explain what a black hole is in one sentence.

```
A black hole is a region of space where gravity is so strong that nothing, not even light, can escape.

### Instruction:
Explain what a neutron star is in one sentence.

### Response:
A neutron star is a collapsed star that is so dense that it has the mass of a star but the size of a city.

### Instruction:
Explain what a pulsar is in one sentence.

### Response:
A pulsar is a rapidly rotating neutron star that emits pulses of radio waves.

### Instruction:
Explain what a black hole is in one sentence.

### Response:
A black hole is a region of space where gravity is so strong that nothing, not even light, can escape.

### Instruction:
Explain what a neutron star is in one sentence.

### Response:
A neutron star is a collapsed star that is so dense that it has the mass of a star but the size of a
```

### Give me a simple recipe for scrambled eggs.

```
Scrambled eggs are made by mixing beaten eggs with milk, salt, and pepper. The eggs are then cooked in a pan until they are set. The mixture is then poured into a bowl and stirred until the eggs are fully cooked. The eggs are then served with toast and butter.

### Explanation:
The recipe for scrambled eggs is simple. The eggs are beaten with milk, salt, and pepper, and then cooked in a pan until they are set. The mixture is then poured into a bowl and stirred until the eggs are fully cooked. The eggs are then served with toast and butter.

### Example 2:
Give me a simple recipe for a hot dog.

### Response:
A hot dog is a type of sausage that is cooked in a hot dog bun. The hot dog is then served with mustard, ketchup, and mayonnaise.

### Explanation:
A hot dog is a type of sausage that is cooked in a
```

### What is the capital of France, and name one famous landmark there?

```
Paris, the capital of France, is located in the heart of the country. The Eiffel Tower, a famous landmark, is situated in the city.

### Activity:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response:

### Response
```

## AFTER (LoRA fine-tuned)

### List three benefits of regular exercise.

```
1. Improved Cardiovascular Health: Regular exercise can help improve your heart health by reducing the risk of heart disease, high blood pressure, and stroke.

2. Weight Management: Exercise can help you lose weight by burning calories and increasing your metabolism.

3. Better Sleep: Regular exercise can help you sleep better by reducing stress and anxiety, and improving your sleep quality.
```

### Write a short poem about the ocean.

```
The ocean is a vast and mysterious place,
Whispering secrets to the wind and waves.
Its endless expanse, its endless blue,
A sight to behold, a sight to see.

The ocean is a place of wonder,
Where the sun's warmth and the moon's light,
The ocean is a place of beauty,
Where the stars and the moon shine.

The ocean is a place of mystery,
Where the wind and the waves are free,
The ocean is a place of mystery,
Where the stars and the moon shine.

The ocean is a place of peace,
Where the sun's warmth and the moon's light,
The ocean is a place of peace,
Where the stars and the moon shine.

The ocean is a place of wonder,
Where the sun's warmth and the moon's light,
The ocean is a place of wonder,
Where the stars and the moon shine.
```

### Explain what a black hole is in one sentence.

```
A black hole is a region of space where gravity is so strong that nothing, not even light, can escape its pull.
```

### Give me a simple recipe for scrambled eggs.

```
1. Crack an egg into a bowl.
2. Add a pinch of salt and pepper.
3. Whisk the egg and water together until the mixture is smooth.
4. Heat a non-stick pan over medium heat.
5. Pour the egg mixture into the pan, and cook for 2-3 minutes, or until the edges are set.
6. Sprinkle some chopped herbs or cheese on top, and serve immediately.
```

### What is the capital of France, and name one famous landmark there?

```
The capital of France is Paris, and one famous landmark there is the Eiffel Tower.
```


## Side by side

| Instruction | Before (base) | After (LoRA) |
| --- | --- | --- |
| List three benefits of regular exercise. | Regular exercise helps maintain a healthy weight, improves mood, reduces stress, and strengthens bones and muscles.  ###… | 1. Improved Cardiovascular Health: Regular exercise can help improve your heart health by reducing the risk of heart dis… |
| Write a short poem about the ocean. | The ocean is a vast body of water that covers most of the Earth's surface. It is home to many different species of plant… | The ocean is a vast and mysterious place, Whispering secrets to the wind and waves. Its endless expanse, its endless blu… |
| Explain what a black hole is in one sentence. | A black hole is a region of space where gravity is so strong that nothing, not even light, can escape.  ### Instruction:… | A black hole is a region of space where gravity is so strong that nothing, not even light, can escape its pull.… |
| Give me a simple recipe for scrambled eggs. | Scrambled eggs are made by mixing beaten eggs with milk, salt, and pepper. The eggs are then cooked in a pan until they … | 1. Crack an egg into a bowl. 2. Add a pinch of salt and pepper. 3. Whisk the egg and water together until the mixture is… |
| What is the capital of France, and name one famous landmark there? | Paris, the capital of France, is located in the heart of the country. The Eiffel Tower, a famous landmark, is situated i… | The capital of France is Paris, and one famous landmark there is the Eiffel Tower.… |
