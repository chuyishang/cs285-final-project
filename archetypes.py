# archetypes.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence

DomainCategory = Literal["TRAVEL", "SHOPPING", "SERVICE", "ENTERTAINMENT", "INFORMATION"]

# targets are what we want the final answer to extract 
@dataclass(frozen=True)
class TargetSpec:
    field: str                    # e.g., "price", "rating", "release_year", "version"
    where: str = "any"            # e.g., "detail", "list", "policy", "faq", "infobox"

@dataclass(frozen=True)
class Archetype:
    """
    An archetype is a reusable task skeleton.

    id: stable identifier used for dedup + coverage stats
    required_interactions: constraints you want the model to bake into the instruction (search/filter/sort/open_detail/etc.)
    section_hints: headings/sections to bias towards (Specifications/FAQ/Policies/etc.)
    default_targets: typical fields to extract for this archetype
    """
    id: str
    required_interactions: List[str] = field(default_factory=list)
    section_hints: List[str] = field(default_factory=list)
    default_targets: List[TargetSpec] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

def _targets(*pairs: tuple[str, str]) -> List[TargetSpec]:
    return [TargetSpec(field=f, where=w) for (f, w) in pairs]

def _mk_group(
    ids: Sequence[str],
    required: Sequence[str] = (),
    sections: Sequence[str] = (),
    targets: Sequence[tuple[str, str]] = (),
    tags: Sequence[str] = (),
) -> List[Archetype]:
    return [
        Archetype(
            id=x,
            required_interactions=list(required),
            section_hints=list(sections),
            default_targets=_targets(*targets),
            tags=list(tags),
        )
        for x in ids
    ]

# ----------------------------
# Registry (grouped)
# ----------------------------
ARCHETYPES: Dict[DomainCategory, List[Archetype]] = {
    "TRAVEL": [
        # Policy / details extraction
        *_mk_group(
            [
                "HOTEL_DETAIL_EXTRACT_CHECKIN_CHECKOUT_TIMES",
                "HOTEL_DETAIL_EXTRACT_CANCELLATION_POLICY_WINDOW",
                "FLIGHT_BAGGAGE_POLICY_EXTRACT_CARRYON_ALLOWANCE",
                "BOOKING_FILTER_FREE_CANCELLATION_EXTRACT_ONE_PROPERTY_NAME",
            ],
            required=("search_or_browse", "open_detail"),
            sections=("Policies", "Cancellation", "Baggage", "House rules"),
            targets=(("checkin_time", "detail"), ("checkout_time", "detail"), ("cancellation_policy", "policy")),
            tags=("policy", "detail"),
        ),
        # Guide reading (Wikivoyage style)
        *_mk_group(
            [
                "DESTINATION_PAGE_EXTRACT_BEST_TIME_TO_VISIT",
                "DESTINATION_PAGE_EXTRACT_GET_IN_AROUND_INFO",
                "TRAVEL_GUIDE_EXTRACT_LOCAL_TRANSPORT_CARD_INFO",
                "TRAVEL_GUIDE_EXTRACT_SAFETY_NOTE_ONE_SENTENCE",
                "TRAVEL_GUIDE_EXTRACT_CURRENCY_TIP",
                "TRAVEL_GUIDE_EXTRACT_NEIGHBORHOODS_LIST_COUNT",
                "TRAVEL_GUIDE_EXTRACT_OPENING_HOURS_FOR_ATTRACTION",
                "TRAVEL_GUIDE_EXTRACT_FOOD_SPECIALTY_AND_WHERE",
                "TRAVEL_GUIDE_EXTRACT_SIMILAR_DESTINATIONS_LINKS_2",
                "WIKIVOYAGE_PHRASEBOOK_EXTRACT_TWO_PHRASES",
                "WIKIVOYAGE_GETTING_AROUND_EXTRACT_ONE_METHOD",
                "WIKIVOYAGE_SLEEP_SECTION_EXTRACT_ONE_BUDGET_OPTION",
                "WIKIVOYAGE_DO_SECTION_EXTRACT_ONE_MUST_SEE",
            ],
            required=("navigate_sections", "scroll_to_heading"),
            sections=("Get in", "Get around", "Stay safe", "Cope", "Eat", "Sleep", "Do"),
            targets=(("fact", "section"),),
            tags=("guide",),
        ),
        # List / top extraction
        *_mk_group(
            [
                "TOP_THINGS_TO_DO_EXTRACT_FIRST_ITEM_AND_LOCATION",
                "ITINERARY_SECTION_EXTRACT_DAY1_FIRST_STOP",
            ],
            required=("open_list", "open_detail_optional"),
            sections=("Do", "See", "Itinerary"),
            targets=(("rank1_name", "list"), ("supporting_detail", "list")),
            tags=("list",),
        ),
        # Booking/kayak sort/filter patterns
        *_mk_group(
            [
                "HOTEL_SEARCH_FILTER_RATING_THEN_EXTRACT_CHEAPEST_PRICE",
                "BOOKING_LIST_SORT_PRICE_THEN_OPEN_DETAIL_EXTRACT_TOTAL",
                "KAYAK_EXPLORE_EXTRACT_CHEAPEST_MONTH_HINT",
            ],
            required=("search_or_browse", "filter_or_sort", "open_detail_optional"),
            sections=("Filters", "Sort", "Price"),
            targets=(("price", "list"), ("rating", "list")),
            tags=("filter", "sort"),
        ),
    ],

    "SHOPPING": [
        *_mk_group(
            [
                "CATEGORY_SORT_PRICE_LOW_HIGH_EXTRACT_FIRST_ITEM_PRICE",
                "SEARCH_KEYWORD_FILTER_RATING_4PLUS_EXTRACT_CHEAPEST",
                "SEARCH_KEYWORD_FILTER_PRICE_RANGE_EXTRACT_COUNT",
                "CATEGORY_SORT_BEST_SELLING_EXTRACT_RANK1_NAME",
            ],
            required=("search_or_category", "sort_or_filter"),
            sections=("Sort", "Filter"),
            targets=(("price", "list"), ("item_name", "list")),
            tags=("list", "sort", "filter"),
        ),
        *_mk_group(
            [
                "PRODUCT_DETAIL_EXTRACT_THREE_SPECS_FROM_SPEC_SECTION",
                "PRODUCT_DETAIL_EXTRACT_DIMENSIONS_WEIGHT",
                "PRODUCT_DETAIL_EXTRACT_WHATS_IN_THE_BOX",
                "PRODUCT_DETAIL_EXTRACT_COMPATIBILITY_LIST_ONE_ITEM",
                "PRODUCT_DETAIL_EXTRACT_MODEL_NUMBER",
                "PRODUCT_DETAIL_EXTRACT_POWER_REQUIREMENTS",
            ],
            required=("open_detail", "scroll_to_heading"),
            sections=("Specifications", "Details", "Overview", "What's included"),
            targets=(("spec_1", "detail"), ("spec_2", "detail"), ("spec_3", "detail")),
            tags=("detail", "specs"),
        ),
        *_mk_group(
            [
                "PRODUCT_DETAIL_COMPARE_TWO_VARIANTS_PRICE_DELTA",
            ],
            required=("open_detail", "switch_variant"),
            sections=("Options", "Size", "Color", "Storage"),
            targets=(("variant_a_price", "detail"), ("variant_b_price", "detail")),
            tags=("variant", "compare"),
        ),
        *_mk_group(
            [
                "RETURN_POLICY_EXTRACT_RETURN_WINDOW_DAYS",
                "SHIPPING_POLICY_EXTRACT_FREE_SHIPPING_THRESHOLD",
                "PRODUCT_DETAIL_EXTRACT_WARRANTY_TERM",
                "PRODUCT_DETAIL_EXTRACT_RETURN_ELIGIBILITY_EXCEPTION",
            ],
            required=("navigate_footer_or_help",),
            sections=("Returns", "Refund", "Shipping", "Warranty"),
            targets=(("return_window_days", "policy"), ("condition", "policy")),
            tags=("policy",),
        ),
        *_mk_group(
            [
                "ETSY_FILTER_HANDMADE_EXTRACT_SHOP_NAME",
                "ETSY_OPEN_ITEM_EXTRACT_MATERIALS_LIST_2",
                "BESTBUY_OPEN_OPENBOX_SECTION_EXTRACT_PRICE_DIFF",
                "AMAZON_OPEN_PRODUCT_EXTRACT_ASIN_AND_PRICE",
                "AMAZON_COMPARE_SIMILAR_ITEMS_EXTRACT_ONE_DIFFERENCE",
                "OPEN_QA_SECTION_EXTRACT_ONE_ANSWER_SNIPPET",
                "OPEN_REVIEW_SUMMARY_EXTRACT_PROS_CONS_KEYWORD",
            ],
            required=("search_or_browse", "open_detail"),
            sections=("Q&A", "Reviews", "Materials", "Open-Box"),
            targets=(("fact", "detail"),),
            tags=("site_specific",),
        ),
    ],

    "SERVICE": [
        *_mk_group(
            [
                "EVENTBRITE_SEARCH_CITY_CATEGORY_EXTRACT_NEXT_EVENT_DATE",
                "EVENTBRITE_FILTER_DATE_THIS_WEEKEND_EXTRACT_EVENT_TITLE",
            ],
            required=("search_or_browse", "filter_or_sort"),
            sections=("Date", "Filters"),
            targets=(("event_title", "list"), ("event_date", "list")),
            tags=("events",),
        ),
        *_mk_group(
            [
                "OPENTABLE_SEARCH_CITY_CUISINE_EXTRACT_FIRST_RESTAURANT_RATING",
                "OPENTABLE_FILTER_TIME_EXTRACT_AVAILABLE_SLOTS_COUNT",
            ],
            required=("search_or_browse", "filter_optional"),
            sections=("Time", "Party size", "Cuisine"),
            targets=(("restaurant_name", "list"), ("rating_or_slots", "list")),
            tags=("restaurants",),
        ),
        *_mk_group(
            [
                "USPS_FAQ_FIND_TOPIC_EXTRACT_KEY_REQUIREMENT",
                "USPS_SERVICE_PRICES_PAGE_EXTRACT_ONE_PRICE_OR_RANGE",
                "USPS_TRACKING_INFO_PAGE_EXTRACT_WHAT_NUMBERS_LOOK_LIKE",
                "HELP_CENTER_FIND_ARTICLE_EXTRACT_STEP_COUNT",
                "HELP_CENTER_EXTRACT_REFUND_TIMEFRAME",
                "HELP_CENTER_EXTRACT_CONTACT_METHODS_LIST_2",
                "HELP_CENTER_EXTRACT_SUPPORTED_HOURS",
                "FAQ_EXTRACT_REFUND_ELIGIBILITY_CONDITION",
            ],
            required=("navigate_help_or_faq", "find_question_or_keyword"),
            sections=("FAQ", "Help", "Support", "Refund", "Contact"),
            targets=(("answer_snippet", "faq"),),
            tags=("faq", "policy"),
        ),
        *_mk_group(
            [
                "STATUS_PAGE_EXTRACT_CURRENT_INCIDENT_TITLE",
                "STATUS_PAGE_EXTRACT_INCIDENT_START_TIME",
            ],
            required=("open_status_page",),
            sections=("Incidents", "Status"),
            targets=(("incident_title", "status"), ("incident_time", "status")),
            tags=("status",),
        ),
        *_mk_group(
            [
                "PRICING_PAGE_EXTRACT_FREE_TIER_LIMIT",
                "PRICING_PAGE_COMPARE_TWO_PLANS_ONE_FEATURE",
                "SERVICE_TERMS_EXTRACT_MINIMUM_AGE",
                "SERVICE_PRIVACY_EXTRACT_DATA_RETENTION_PERIOD",
            ],
            required=("open_pricing_or_terms",),
            sections=("Pricing", "Plans", "Terms", "Privacy"),
            targets=(("limit_or_difference", "policy"),),
            tags=("pricing", "terms"),
        ),
        *_mk_group(
            [
                "FORM_PAGE_FIND_VALIDATION_MESSAGE_WITH_TEST_TEXT",
                "SEARCH_FEATURE_EXTRACT_AUTOCOMPLETE_BEHAVIOR",
            ],
            required=("interact_with_ui_control",),
            sections=("Form", "Search"),
            targets=(("ui_feedback_text", "page"),),
            tags=("interaction",),
        ),
    ],

    "ENTERTAINMENT": [
        *_mk_group(
            [
                "IMDB_TITLE_EXTRACT_RELEASE_YEAR_AND_RUNTIME",
                "IMDB_TITLE_EXTRACT_DIRECTOR_AND_TOP_BILLED_STAR",
                "IMDB_TITLE_EXTRACT_GENRE_LIST_2",
                "IMDB_CHART_PICK_TOP1_EXTRACT_TITLE_AND_RATING",
            ],
            required=("search_or_chart", "open_detail"),
            sections=("Top cast", "Details", "Genres"),
            targets=(("title", "detail"), ("year_or_rating", "detail")),
            tags=("imdb",),
        ),
        *_mk_group(
            [
                "ROTTENTOMATOES_EXTRACT_TOMATOMETER_AND_AUDIENCE_SCORE",
                "ROTTENTOMATOES_EXTRACT_CRITICS_CONSENSUS_LINE",
            ],
            required=("search_or_browse", "open_detail"),
            sections=("Critics Consensus",),
            targets=(("tomatometer", "detail"), ("audience_score", "detail")),
            tags=("rottentomatoes",),
        ),
        *_mk_group(
            [
                "GOODREADS_BOOK_EXTRACT_AUTHOR_AND_FIRST_PUB_YEAR",
                "GOODREADS_BOOK_EXTRACT_AVG_RATING_AND_RATINGS_COUNT",
                "GOODREADS_LIST_PICK_TOP1_EXTRACT_TITLE_AND_TAG",
            ],
            required=("search_or_list", "open_detail"),
            sections=("Ratings", "Details"),
            targets=(("author_or_title", "detail"), ("rating_or_year", "detail")),
            tags=("goodreads",),
        ),
        *_mk_group(
            [
                "ENTERTAINMENT_DETAIL_EXTRACT_CONTENT_RATING",
                "ENTERTAINMENT_DETAIL_EXTRACT_LANGUAGE_COUNTRY",
                "ENTERTAINMENT_DETAIL_EXTRACT_EPISODE_COUNT_IF_SERIES",
                "ENTERTAINMENT_DETAIL_EXTRACT_SYNOPSIS_FIRST_SENTENCE",
                "ENTERTAINMENT_CAST_PAGE_EXTRACT_CHARACTER_NAME",
                "ENTERTAINMENT_SIMILAR_TITLES_EXTRACT_TWO_TITLES",
                "ENTERTAINMENT_REVIEWS_SECTION_EXTRACT_ONE_REVIEW_HEADLINE",
                "ENTERTAINMENT_PHOTOS_EXTRACT_ONE_CAPTION",
                "ENTERTAINMENT_AWARDS_SECTION_EXTRACT_ONE_AWARD",
                "ENTERTAINMENT_LIST_SORT_BY_RATING_EXTRACT_TOP",
                "ENTERTAINMENT_LIST_FILTER_BY_YEAR_EXTRACT_FIRST",
                "ENTERTAINMENT_BROWSE_BY_GENRE_PICK_FIRST_EXTRACT_METADATA",
                "ENTERTAINMENT_FAQ_TRIVIA_EXTRACT_ONE_TRIVIA",
            ],
            required=("open_detail", "scroll_to_section"),
            sections=("Overview", "Synopsis", "Cast", "Awards", "Reviews"),
            targets=(("fact", "detail"),),
            tags=("detail",),
        ),
    ],

    "INFORMATION": [
        *_mk_group(
            [
                "WIKIPEDIA_INFOBOX_EXTRACT_BIRTH_OR_FOUNDED_DATE",
                "WIKIPEDIA_FIRST_PARAGRAPH_EXTRACT_DEFINITION_SNIPPET",
                "WIKIPEDIA_HISTORY_SECTION_EXTRACT_ONE_DATED_EVENT",
                "WIKIPEDIA_TABLE_EXTRACT_TOP_ROW_VALUE",
                "WIKIPEDIA_LIST_PAGE_EXTRACT_FIRST_ITEM_AND_ATTRIBUTE",
            ],
            required=("open_article", "scroll_to_section_optional"),
            sections=("Infobox", "History"),
            targets=(("fact", "article"),),
            tags=("wikipedia",),
        ),
        *_mk_group(
            [
                "GITHUB_README_EXTRACT_ONE_COMMAND_LINE",
                "GITHUB_RELEASES_EXTRACT_LATEST_TAG_AND_DATE",
                "GITHUB_LICENSE_EXTRACT_LICENSE_TYPE",
                "GITHUB_ISSUES_FILTER_LABEL_EXTRACT_OPEN_COUNT",
                "GITHUB_ACTIONS_BADGE_EXTRACT_STATUS_TEXT",
            ],
            required=("navigate_repo", "open_tab_optional"),
            sections=("README", "Releases", "License", "Issues"),
            targets=(("fact", "repo"),),
            tags=("github",),
        ),
        *_mk_group(
            [
                "PYPI_PROJECT_EXTRACT_LATEST_VERSION_AND_RELEASE_DATE",
                "PYPI_CLASSIFIERS_EXTRACT_PYTHON_REQUIRES",
                "PYPI_PROJECT_EXTRACT_DEPENDENCIES_COUNT_IF_SHOWN",
            ],
            required=("search_or_open_project",),
            sections=("Release history", "Meta", "Requires-Python"),
            targets=(("version", "page"), ("release_date", "page")),
            tags=("pypi",),
        ),
        *_mk_group(
            [
                "HUGGINGFACE_MODEL_EXTRACT_LICENSE_AND_TASK",
                "HUGGINGFACE_MODEL_EXTRACT_BASE_MODEL_OR_ARCH",
                "HUGGINGFACE_MODEL_EXTRACT_DOWNLOADS_OR_LIKES",
                "HF_DATASET_EXTRACT_SIZE_OR_SPLITS",
            ],
            required=("search_or_open_model",),
            sections=("Model card", "License", "Downloads"),
            targets=(("fact", "page"),),
            tags=("huggingface",),
        ),
        *_mk_group(
            [
                "STACKOVERFLOW_ANSWER_EXTRACT_ACCEPTED_ANSWER_KEY_LINE",
                "STACKOVERFLOW_EXTRACT_SCORE_AND_POST_DATE",
            ],
            required=("search_or_open_question", "locate_answer"),
            sections=("Accepted Answer",),
            targets=(("fact", "page"),),
            tags=("stackoverflow",),
        ),
        *_mk_group(
            [
                "DOCS_NAV_FIND_PAGE_EXTRACT_PARAMETER_DEFAULT",
                "DOCS_SEARCH_EXTRACT_ONE_CODE_SNIPPET_LINE",
                "DOCS_TUTORIAL_EXTRACT_PREREQUISITES_LIST_2",
                "DOCS_CHANGELOG_EXTRACT_LATEST_BREAKING_CHANGE",
                "DOCS_COMPATIBILITY_EXTRACT_SUPPORTED_VERSIONS",
                "DOCS_API_REFERENCE_EXTRACT_RETURN_TYPE",
            ],
            required=("navigate_docs", "open_page"),
            sections=("Parameters", "Changelog", "Compatibility", "API Reference"),
            targets=(("fact", "docs"),),
            tags=("docs",),
        ),
    ],
}
