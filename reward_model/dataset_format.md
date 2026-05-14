dataset format:
sample_id	string	Unique hash identifying the trajectory
instruction	string	JSON-encoded task instruction (contains a low_level key or similar)
trajectory	string	JSON-encoded trajectory: a dict keyed by step index, each entry containing the agent's parsed action and screenshot filename
images	list[bytes]	List of screenshot structs; bytes is the raw image data, path is the filename used to match against trajectory steps
image_paths	list[path]	List of paths to screenshots used to match against trajectory steps

trajectory format (each dictionary in the trajectory column has this format):
screenshot	string	Filename matching an entry in the images list
action	dict	The agent action: action_str (parseable action string), action_description (natural language), and action_output (structured dict with thought, action_name, and action parameters)
other_obs	dict	Browser state: current url, page_index, open_pages_titles, open_pages_urls
action_timestamp	float	Unix timestamp of the action