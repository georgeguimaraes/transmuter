defmodule Transmuter.SequenceLengthsTest do
  use ExUnit.Case, async: true

  alias Transmuter.{Repo, Serving}

  test "the default lengths stop at 512 tokens and include the task limit once" do
    repo = %Repo{tokenizer_config: %{}, config: %{}}

    assert Serving.sequence_lengths(repo, nil) == [32, 64, 128, 256, 512]
    assert Serving.sequence_lengths(repo, 447) == [32, 64, 128, 256, 447]
    assert Serving.sequence_lengths(repo, 64) == [32, 64]
    assert Serving.sequence_lengths(repo, 16) == [16]
  end

  test "the smallest tokenizer, model or task limit sets the last length" do
    repo = %Repo{
      tokenizer_config: %{"model_max_length" => 96},
      config: %{"max_position_embeddings" => 192}
    }

    assert Serving.sequence_lengths(repo, 256) == [32, 64, 96]
    assert Serving.sequence_lengths(%{repo | tokenizer_config: %{}}, 256) == [32, 64, 128, 192]
    assert Serving.sequence_lengths(repo, 48) == [32, 48]
  end
end
